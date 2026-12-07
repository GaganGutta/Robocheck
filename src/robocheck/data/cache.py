"""Decode each video once into a small cache that every check reads.

In a single decode pass, per episode and camera, the cache stores:
  * statistics of every frame (mean, std, difference to the previous frame, Laplacian
    variance, and Laplacian variance under each blur sigma used for fault injection), computed
    at `stats_width` (0 = native resolution). The blank, frozen and blur checks read these, so
    they see every frame.
  * gray frames at reduced width, every `stride` frames, for the idle check's scene change
    and the failure strips
  * a few evenly spaced color thumbnails, for the camera drift embeddings
  * the presentation time of every video frame, for the timing check

Robot arrays (timestamps, actions, states, effort) are copied next to them so the checks never
touch the raw parquet files again.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from robocheck.data.episode import CameraFrames, episode_dir, save_camera, save_robot
from robocheck.data.framestats import StatsAccumulator
from robocheck.data.lerobot import DatasetMeta, EpisodeRef, read_robot_arrays


@dataclass(frozen=True)
class CacheParams:
    target_fps: float = 10.0
    width: int = 160
    thumbs_per_episode: int = 8
    thumb_width: int = 128
    stats_width: int = 0  # 0 = native resolution
    blur_sigmas_native_px: tuple[float, ...] = (1.5, 3.0, 6.0)
    threads_per_worker: int = 1
    segments_per_job: int = 8

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> CacheParams:
        fields = cls.__dataclass_fields__
        kw = {k: v for k, v in section.items() if k in fields}
        if "blur_sigmas_native_px" in kw:
            kw["blur_sigmas_native_px"] = tuple(float(x) for x in kw["blur_sigmas_native_px"])
        return cls(**kw)

    def stride(self, fps: float) -> int:
        return max(1, int(fps // self.target_fps))


def scaled_hw(src_hw: tuple[int, int], width: int) -> tuple[int, int]:
    h, w = src_hw
    if width <= 0 or width >= w:
        return h, w
    return max(2, int(round(h * width / w / 2)) * 2), width


@dataclass(frozen=True)
class SegmentJob:
    out_dir: str
    from_ts: float
    to_ts: float
    length: int


@dataclass(frozen=True)
class DecodeJob:
    video: str
    camera: str
    fps: float
    src_hw: tuple[int, int]
    segments: tuple[SegmentJob, ...]  # sorted by from_ts


@dataclass
class DecodeStats:
    video: str
    camera: str
    segments: int
    frames_covered: int  # native frames in the requested segments
    frames_decoded: int
    seconds: float


@dataclass
class _SegAcc:
    job: SegmentJob
    thumb_targets: np.ndarray
    stats: StatsAccumulator
    gray: list[np.ndarray] = field(default_factory=list)
    frame_idx: list[int] = field(default_factory=list)
    pts: list[float] = field(default_factory=list)
    thumbs: list[np.ndarray] = field(default_factory=list)
    thumb_idx: list[int] = field(default_factory=list)
    done: bool = False


def _finalize(
    acc: _SegAcc, camera: str, hw: tuple[int, int], thw: tuple[int, int], shw: tuple[int, int]
) -> None:
    gray = np.stack(acc.gray) if acc.gray else np.zeros((0, *hw), np.uint8)
    thumbs = np.stack(acc.thumbs) if acc.thumbs else np.zeros((0, *thw, 3), np.uint8)
    frames = CameraFrames(
        gray=gray,
        frame_idx=np.asarray(acc.frame_idx, np.int64),
        pts=np.sort(np.asarray(acc.pts, np.float64)),
        thumbs=thumbs,
        thumb_idx=np.asarray(acc.thumb_idx, np.int64),
        **acc.stats.arrays(),
        blur_sigmas=acc.stats.sigmas_native,
        stats_hw=shw,
    )
    save_camera(Path(acc.job.out_dir), camera, frames)
    acc.done = True
    acc.gray, acc.thumbs = [], []
    acc.stats = StatsAccumulator(acc.stats.sigmas_px, acc.stats.sigmas_native)


def decode_job(job: DecodeJob, params: CacheParams) -> DecodeStats:
    """Decode the requested segments of one video file and write their cache entries."""
    import av

    t0 = time.perf_counter()
    stride = params.stride(job.fps)
    hw = scaled_hw(job.src_hw, params.width)
    thw = scaled_hw(job.src_hw, params.thumb_width)
    shw = scaled_hw(job.src_hw, params.stats_width)
    scale = shw[1] / job.src_hw[1]
    sigmas_px = tuple(s * scale for s in params.blur_sigmas_native_px)
    tol = 0.25 / job.fps
    segs = job.segments
    starts = np.array([s.from_ts for s in segs])
    k = params.thumbs_per_episode
    accs = []
    for s in segs:
        targets = np.unique(np.round(np.linspace(0, s.length - 1, k)).astype(int))
        stats = StatsAccumulator(sigmas_px, params.blur_sigmas_native_px)
        accs.append(_SegAcc(s, targets, stats))
    end_time = segs[-1].to_ts
    margin = 1.0  # seconds; covers frames still buffered in a threaded decoder
    decoded = 0
    nxt = 0  # first segment that is not finalized yet

    def seg_of(t: float) -> int:
        i = int(np.searchsorted(starts, t + tol, side="right")) - 1
        return i if i >= 0 and t < segs[i].to_ts - tol else -1

    with av.open(job.video) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = params.threads_per_worker
        tb = float(stream.time_base)
        if segs[0].from_ts > 1.0:
            container.seek(int(segs[0].from_ts / tb), stream=stream, backward=True)
        for packet in container.demux(stream):
            ptime = None if packet.pts is None else packet.pts * tb
            if ptime is not None:
                i = seg_of(ptime)
                if i >= 0:
                    accs[i].pts.append(ptime - segs[i].from_ts)
            for frame in packet.decode():
                decoded += 1
                if frame.pts is None:
                    continue
                t = frame.pts * tb
                i = seg_of(t)
                if i < 0 or accs[i].done:
                    continue
                a = accs[i]
                idx = int(round((t - segs[i].from_ts) * job.fps))
                g = frame.reformat(width=shw[1], height=shw[0], format="gray").to_ndarray()
                g = np.ascontiguousarray(g[:, : shw[1]])
                a.stats.add(g, idx)
                if idx % stride == 0:
                    small = (
                        g if shw == hw else cv2.resize(g, hw[::-1], interpolation=cv2.INTER_AREA)
                    )
                    a.gray.append(small)
                    a.frame_idx.append(idx)
                thumb = None
                targets = a.thumb_targets
                while len(a.thumbs) < len(targets) and idx >= targets[len(a.thumbs)]:
                    if thumb is None:
                        rgb = frame.reformat(width=thw[1], height=thw[0], format="rgb24")
                        thumb = np.ascontiguousarray(rgb.to_ndarray()[:, : thw[1]])
                    a.thumbs.append(thumb)
                    a.thumb_idx.append(idx)
            if ptime is not None:
                while nxt < len(segs) and ptime > segs[nxt].to_ts + margin:
                    _finalize(accs[nxt], job.camera, hw, thw, shw)
                    nxt += 1
                if ptime > end_time + margin:
                    break
    for a in accs:
        if not a.done:
            _finalize(a, job.camera, hw, thw, shw)
    return DecodeStats(
        video=job.video,
        camera=job.camera,
        segments=len(segs),
        frames_covered=sum(s.length for s in segs),
        frames_decoded=decoded,
        seconds=time.perf_counter() - t0,
    )


def episode_meta(ref: EpisodeRef, meta: DatasetMeta, dataset: str) -> dict[str, Any]:
    return {
        "uid": ref.uid,
        "dataset": dataset,
        "repo_id": ref.repo_id,
        "episode_index": ref.episode_index,
        "task": ref.task,
        "fps": ref.fps,
        "declared_length": ref.length,
        "robot_type": meta.robot_type,
        "cameras": list(meta.cameras),
        "action_names": list(meta.action_names),
        "state_names": list(meta.state_names),
        "video_segments": {c: [v.from_ts, v.to_ts] for c, v in ref.videos.items()},
        "frame_shapes": {c: list(hw) for c, hw in meta.frame_shapes.items()},
        # relative to the dataset snapshot root, for previews in the labeling tool and report
        "video_files": {c: v.path.relative_to(meta.root).as_posix() for c, v in ref.videos.items()},
    }


def make_jobs(
    metas: Iterable[DatasetMeta],
    dataset: str,
    cache_root: Path,
    params: CacheParams,
    episodes: set[str] | None = None,
) -> list[DecodeJob]:
    """Group episode segments by video file, then split into jobs of a few segments each."""
    jobs: list[DecodeJob] = []
    for meta in metas:
        by_file: dict[tuple[str, str], list[SegmentJob]] = {}
        for ref in meta.episodes:
            if episodes is not None and ref.uid not in episodes:
                continue
            out = str(episode_dir(cache_root, dataset, ref.uid))
            for cam, seg in ref.videos.items():
                by_file.setdefault((cam, str(seg.path)), []).append(
                    SegmentJob(out, seg.from_ts, seg.to_ts, ref.length)
                )
        for (cam, video), segs in by_file.items():
            segs.sort(key=lambda s: s.from_ts)
            n = max(1, params.segments_per_job)
            for i in range(0, len(segs), n):
                jobs.append(
                    DecodeJob(video, cam, meta.fps, meta.frame_shapes[cam], tuple(segs[i : i + n]))
                )
    # Largest jobs first so the pool finishes evenly.
    jobs.sort(key=lambda j: -sum(s.length for s in j.segments))
    return jobs


def write_robot_cache(
    metas: Iterable[DatasetMeta], dataset: str, cache_root: Path, episodes: set[str] | None = None
) -> int:
    n = 0
    for meta in metas:
        for ref in meta.episodes:
            if episodes is not None and ref.uid not in episodes:
                continue
            arrays = read_robot_arrays(ref)
            save_robot(
                episode_dir(cache_root, dataset, ref.uid), arrays, episode_meta(ref, meta, dataset)
            )
            n += 1
    return n


def single_threaded_worker() -> None:
    """Each worker process does its own work on one core. OpenCV otherwise starts a thread per
    core inside every worker, and with one worker per core the threads fight each other."""
    cv2.setNumThreads(1)


def run_jobs(
    jobs: list[DecodeJob],
    params: CacheParams,
    workers: int,
    progress: Callable[[int, int, DecodeStats], None] | None = None,
) -> list[DecodeStats]:
    stats: list[DecodeStats] = []
    if workers <= 1:
        for i, job in enumerate(jobs):
            s = decode_job(job, params)
            stats.append(s)
            if progress:
                progress(i + 1, len(jobs), s)
        return stats
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=single_threaded_worker,
    ) as pool:
        futures = [pool.submit(decode_job, job, params) for job in jobs]
        for i, fut in enumerate(as_completed(futures)):
            s = fut.result()
            stats.append(s)
            if progress:
                progress(i + 1, len(jobs), s)
    return stats


def write_manifest(cache_root: Path, dataset: str, params: CacheParams, extra: dict) -> None:
    path = cache_root / dataset / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"params": asdict(params), **extra}, indent=1), encoding="utf-8")
