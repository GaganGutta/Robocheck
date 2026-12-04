"""Read LeRobot dataset metadata (codebase v2.x and v3.0) from a local snapshot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CAMERA_PREFIX = "observation.images."


@dataclass(frozen=True)
class VideoSegment:
    """Where one camera's frames for one episode live inside a video file."""

    path: Path
    from_ts: float  # start of the episode inside the file, seconds
    to_ts: float  # end of the episode inside the file, seconds


@dataclass(frozen=True)
class EpisodeRef:
    repo_id: str
    episode_index: int
    length: int
    task: str
    fps: float
    data_path: Path
    videos: dict[str, VideoSegment]  # short camera name -> segment

    @property
    def uid(self) -> str:
        return f"{self.repo_id.split('/')[-1]}/{self.episode_index:06d}"


@dataclass(frozen=True)
class DatasetMeta:
    repo_id: str
    root: Path
    version: str
    fps: float
    robot_type: str
    cameras: tuple[str, ...]
    frame_shapes: dict[str, tuple[int, int]]  # camera -> (height, width)
    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    has_effort: bool
    episodes: tuple[EpisodeRef, ...]

    @property
    def total_frames(self) -> int:
        return sum(e.length for e in self.episodes)


def _names(feature: dict) -> tuple[str, ...]:
    names = feature.get("names")
    dim = int(np.prod(feature.get("shape", [0])))
    if isinstance(names, dict):  # e.g. {"motors": [...]}
        names = next(iter(names.values()), None)
    if isinstance(names, list) and names and isinstance(names[0], list):
        names = [n for sub in names for n in sub]
    if not isinstance(names, list) or len(names) != dim:
        names = [f"dim_{i}" for i in range(dim)]
    return tuple(str(n) for n in names)


def _camera_shapes(features: dict) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for key, feat in features.items():
        if key.startswith(CAMERA_PREFIX) and feat.get("dtype") == "video":
            shape = feat["shape"]
            names = feat.get("names") or ["height", "width", "channels"]
            if names[0] in ("channels", "channel", "c"):
                h, w = shape[1], shape[2]
            else:
                h, w = shape[0], shape[1]
            shapes[key[len(CAMERA_PREFIX) :]] = (int(h), int(w))
    return dict(sorted(shapes.items()))


def load_meta(root: Path, repo_id: str) -> DatasetMeta:
    """Parse a downloaded LeRobot dataset snapshot rooted at `root`."""
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    version = str(info.get("codebase_version", "v2.0"))
    fps = float(info["fps"])
    features = info["features"]
    shapes = _camera_shapes(features)
    cameras = tuple(shapes)
    if version.startswith("v3"):
        episodes = _episodes_v3(root, repo_id, info, cameras, fps)
    elif version.startswith("v2"):
        episodes = _episodes_v2(root, repo_id, info, cameras, fps)
    else:
        raise ValueError(f"{repo_id}: unsupported LeRobot codebase version {version}")
    return DatasetMeta(
        repo_id=repo_id,
        root=root,
        version=version,
        fps=fps,
        robot_type=str(info.get("robot_type") or "unknown"),
        cameras=cameras,
        frame_shapes=shapes,
        action_names=_names(features["action"]),
        state_names=_names(features["observation.state"]),
        has_effort="observation.effort" in features,
        episodes=tuple(sorted(episodes, key=lambda e: e.episode_index)),
    )


def _task_lookup_v3(root: Path) -> dict[int, str]:
    table = pq.read_table(root / "meta" / "tasks.parquet").to_pandas()
    if "task" in table.columns:
        return dict(zip(table["task_index"].astype(int), table["task"].astype(str), strict=True))
    # Older v3 exports keep the task string as the index.
    return {int(idx): str(task) for task, idx in zip(table.index, table["task_index"], strict=True)}


def _episodes_v3(
    root: Path, repo_id: str, info: dict, cameras: tuple[str, ...], fps: float
) -> list[EpisodeRef]:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{repo_id}: no meta/episodes parquet files under {root}")
    wanted = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
    for cam in cameras:
        key = f"videos/{CAMERA_PREFIX}{cam}"
        wanted += [f"{key}/{s}" for s in ("chunk_index", "file_index", "from_timestamp")]
        wanted.append(f"{key}/to_timestamp")
    frames = []
    for f in files:
        names = set(pq.read_schema(f).names)
        frames.append(pq.read_table(f, columns=[c for c in wanted if c in names]).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    episodes: list[EpisodeRef] = []
    for r in df.to_dict("records"):
        data_path = root / info["data_path"].format(
            chunk_index=int(r["data/chunk_index"]), file_index=int(r["data/file_index"])
        )
        videos: dict[str, VideoSegment] = {}
        for cam in cameras:
            key = f"videos/{CAMERA_PREFIX}{cam}"
            if f"{key}/file_index" not in r:
                continue
            vpath = root / info["video_path"].format(
                video_key=f"{CAMERA_PREFIX}{cam}",
                chunk_index=int(r[f"{key}/chunk_index"]),
                file_index=int(r[f"{key}/file_index"]),
            )
            videos[cam] = VideoSegment(
                vpath, float(r[f"{key}/from_timestamp"]), float(r[f"{key}/to_timestamp"])
            )
        tasks = r.get("tasks")
        task = str(list(tasks)[0]) if tasks is not None and len(tasks) else ""
        episodes.append(
            EpisodeRef(
                repo_id=repo_id,
                episode_index=int(r["episode_index"]),
                length=int(r["length"]),
                task=task,
                fps=fps,
                data_path=data_path,
                videos=videos,
            )
        )
    return episodes


def _episodes_v2(
    root: Path, repo_id: str, info: dict, cameras: tuple[str, ...], fps: float
) -> list[EpisodeRef]:
    chunks_size = int(info.get("chunks_size", 1000))
    episodes: list[EpisodeRef] = []
    lines = (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        idx = int(e["episode_index"])
        chunk = idx // chunks_size
        data_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=idx)
        length = int(e["length"])
        videos = {
            cam: VideoSegment(
                root
                / info["video_path"].format(
                    episode_chunk=chunk, video_key=f"{CAMERA_PREFIX}{cam}", episode_index=idx
                ),
                0.0,
                length / fps,
            )
            for cam in cameras
        }
        tasks = e.get("tasks") or [""]
        episodes.append(
            EpisodeRef(repo_id, idx, length, str(tasks[0]), fps, data_path, videos)
        )
    return episodes


def _fixed_list_to_numpy(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(arr)
    flat = arr.flatten().to_numpy(zero_copy_only=False)
    return flat.reshape(n, -1) if n else flat.reshape(0, 0)


@lru_cache(maxsize=4)
def _read_data_file(path: Path, columns: tuple[str, ...]) -> pa.Table:
    names = set(pq.read_schema(path).names)
    return pq.read_table(path, columns=[c for c in columns if c in names])


ROBOT_COLUMNS = (
    "episode_index",
    "frame_index",
    "timestamp",
    "action",
    "observation.state",
    "observation.effort",
)


def read_robot_arrays(ref: EpisodeRef) -> dict[str, np.ndarray]:
    """Per-step arrays for one episode, sorted by frame index."""
    table = _read_data_file(ref.data_path, ROBOT_COLUMNS)
    ep = table.column("episode_index").to_numpy()
    mask = ep == ref.episode_index
    sub = table.filter(pa.array(mask)) if not mask.all() else table
    order = np.argsort(sub.column("frame_index").to_numpy(), kind="stable")
    out = {
        "frame_index": sub.column("frame_index").to_numpy()[order].astype(np.int64),
        "timestamps": sub.column("timestamp").to_numpy()[order].astype(np.float64),
        "actions": _fixed_list_to_numpy(sub.column("action"))[order].astype(np.float32),
        "states": _fixed_list_to_numpy(sub.column("observation.state"))[order].astype(np.float32),
    }
    if "observation.effort" in sub.column_names:
        eff = _fixed_list_to_numpy(sub.column("observation.effort"))[order]
        out["effort"] = eff.astype(np.float32)
    return out
