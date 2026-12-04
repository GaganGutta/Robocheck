"""The common in-memory episode format every check consumes."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CameraFrames:
    """Low resolution view of one camera for one episode."""

    gray: np.ndarray  # (N, h, w) uint8, cached frames
    frame_idx: np.ndarray  # (N,) int64, native frame index of each cached frame
    pts: np.ndarray  # (M,) float64, episode-relative presentation time of every video frame
    thumbs: np.ndarray  # (K, th, tw, 3) uint8 color thumbnails
    thumb_idx: np.ndarray  # (K,) int64, native frame index of each thumbnail

    def copy(self) -> CameraFrames:
        return CameraFrames(
            self.gray.copy(),
            self.frame_idx.copy(),
            self.pts.copy(),
            self.thumbs.copy(),
            self.thumb_idx.copy(),
        )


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
        with np.load(path) as c:
            frames[cam] = CameraFrames(
                c["gray"], c["frame_idx"], c["pts"], c["thumbs"], c["thumb_idx"]
            )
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
