"""The common in-memory episode format every check consumes."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

STAT_FIELDS = ("stat_idx", "stat_mean", "stat_std", "stat_diff", "stat_lap", "stat_lap_blur")


@dataclass
class CameraFrames:
    """One camera for one episode: full-rate frame statistics plus a low resolution view.

    The stat_* arrays have one entry per decoded video frame (every frame, no subsampling).
    The gray frames and thumbnails are subsampled and only feed the camera drift check, the
    scene-change part of the idle check and the failure strips.
    """

    gray: np.ndarray  # (N, h, w) uint8, cached frames every `stride` frames
    frame_idx: np.ndarray  # (N,) int64, native frame index of each cached frame
    pts: np.ndarray  # (M,) float64, episode-relative presentation time of every video frame
    thumbs: np.ndarray  # (K, th, tw, 3) uint8 color thumbnails
    thumb_idx: np.ndarray  # (K,) int64, native frame index of each thumbnail
    stat_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    stat_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    stat_std: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    stat_diff: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    stat_lap: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    stat_lap_blur: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    blur_sigmas: tuple[float, ...] = ()  # native pixels, one per stat_lap_blur column
    stats_hw: tuple[int, int] = (0, 0)  # resolution the stats were computed at

    def copy(self) -> CameraFrames:
        return CameraFrames(
            self.gray.copy(),
            self.frame_idx.copy(),
            self.pts.copy(),
            self.thumbs.copy(),
            self.thumb_idx.copy(),
            *(getattr(self, f).copy() for f in STAT_FIELDS),
            blur_sigmas=self.blur_sigmas,
            stats_hw=self.stats_hw,
        )

    def select_stats(self, mask: np.ndarray) -> None:
        for f in STAT_FIELDS:
            setattr(self, f, getattr(self, f)[mask])


@dataclass
class Episode:
    uid: str
    dataset: str
    repo_id: str
    episode_index: int
    task: str
    fps: float
    timestamps: np.ndarray  # (T,) seconds, from the data table
    frame_index: np.ndarray  # (T,)
    actions: np.ndarray  # (T, A)
    states: np.ndarray  # (T, S)
    effort: np.ndarray | None  # (T, S) or None
    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    frames: dict[str, CameraFrames]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.timestamps)

    @property
    def duration_s(self) -> float:
        return self.length / self.fps

    @property
    def cameras(self) -> list[str]:
        return list(self.frames)

    def copy(self) -> Episode:
        return Episode(
            uid=self.uid,
            dataset=self.dataset,
            repo_id=self.repo_id,
            episode_index=self.episode_index,
            task=self.task,
            fps=self.fps,
            timestamps=self.timestamps.copy(),
            frame_index=self.frame_index.copy(),
            actions=self.actions.copy(),
            states=self.states.copy(),
            effort=None if self.effort is None else self.effort.copy(),
            action_names=self.action_names,
            state_names=self.state_names,
            frames={k: v.copy() for k, v in self.frames.items()},
            # derived features are dropped so a modified copy recomputes them
            meta=copy.deepcopy({k: v for k, v in self.meta.items() if k != "_features"}),
        )


ROBOT_FILE = "robot.npz"
META_FILE = "meta.json"


def episode_dir(cache_root: Path, dataset: str, uid: str) -> Path:
    return cache_root / dataset / uid


def save_robot(directory: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / ROBOT_FILE, **arrays)
    (directory / META_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")


def save_camera(directory: Path, camera: str, frames: CameraFrames) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / f"cam_{camera}.npz",
        gray=frames.gray,
        frame_idx=frames.frame_idx,
        pts=frames.pts,
        thumbs=frames.thumbs,
        thumb_idx=frames.thumb_idx,
        blur_sigmas=np.asarray(frames.blur_sigmas, np.float64),
        stats_hw=np.asarray(frames.stats_hw, np.int64),
        **{f: getattr(frames, f) for f in STAT_FIELDS},
    )


def load_camera(path: Path) -> CameraFrames:
    with np.load(path) as c:
        return CameraFrames(
            c["gray"],
            c["frame_idx"],
            c["pts"],
            c["thumbs"],
            c["thumb_idx"],
            *(c[f] for f in STAT_FIELDS),
            blur_sigmas=tuple(float(x) for x in c["blur_sigmas"]),
            stats_hw=(int(c["stats_hw"][0]), int(c["stats_hw"][1])),
        )


def load_episode(directory: Path) -> Episode:
    meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    with np.load(directory / ROBOT_FILE) as r:
        robot = {k: r[k] for k in r.files}
    frames: dict[str, CameraFrames] = {}
    for cam in meta["cameras"]:
        path = directory / f"cam_{cam}.npz"
        if not path.exists():
            continue
        frames[cam] = load_camera(path)
    return Episode(
        uid=meta["uid"],
        dataset=meta["dataset"],
        repo_id=meta["repo_id"],
        episode_index=int(meta["episode_index"]),
        task=meta["task"],
        fps=float(meta["fps"]),
        timestamps=robot["timestamps"],
        frame_index=robot["frame_index"],
        actions=robot["actions"],
        states=robot["states"],
        effort=robot.get("effort"),
        action_names=tuple(meta["action_names"]),
        state_names=tuple(meta["state_names"]),
        frames=frames,
        meta={k: v for k, v in meta.items() if k not in ("action_names", "state_names")},
    )


def iter_episode_dirs(cache_root: Path, dataset: str) -> list[Path]:
    base = cache_root / dataset
    return sorted(p.parent for p in base.glob(f"*/*/{META_FILE}"))


def iter_episodes(cache_root: Path, dataset: str) -> Iterator[Episode]:
    for d in iter_episode_dirs(cache_root, dataset):
        yield load_episode(d)
