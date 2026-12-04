"""Small signal helpers shared by the checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from robocheck.data.episode import Episode

MAD_TO_STD = 1.4826


def robust_center_scale(x: np.ndarray) -> tuple[float, float]:
    """Median and MAD-based standard deviation, ignoring non-finite values."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    scale = float(np.median(np.abs(x - med)) * MAD_TO_STD)
    return med, scale if scale > 1e-12 else float(np.std(x) or 1e-6)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def longest_run(mask: np.ndarray) -> int:
    r = runs(mask)
    return max((e - s for s, e in r), default=0)


def memo(ep: Episode, key: str, fn: Callable[[], Any]) -> Any:
    """Compute a per-episode feature once and keep it on the episode."""
    store = ep.meta.setdefault("_features", {})
    if key not in store:
        store[key] = fn()
    return store[key]


def frame_mean_std(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = gray.reshape(len(gray), -1).astype(np.float32) / 255.0
    return g.mean(axis=1), g.std(axis=1)


def motion_energy(gray: np.ndarray) -> np.ndarray:
    """Mean absolute difference to the previous cached frame, in [0, 1]. First value copies the
    second so the array aligns with frames."""
    if len(gray) < 2:
        return np.zeros(len(gray), np.float32)
    d = np.abs(np.diff(gray.astype(np.int16), axis=0)).reshape(len(gray) - 1, -1)
    e = d.mean(axis=1).astype(np.float32) / 255.0
    return np.concatenate([e[:1], e])


def laplacian_var(gray: np.ndarray) -> np.ndarray:
    return np.array([cv2.Laplacian(g, cv2.CV_32F).var() for g in gray], np.float64)


def is_wrist(camera: str) -> bool:
    return "wrist" in camera.lower() or "hand" in camera.lower()


@dataclass
class RobotNorm:
    """Per-channel scales so joint speeds in different units can be combined."""

    action_scale: np.ndarray = field(default_factory=lambda: np.ones(0))
    state_scale: np.ndarray = field(default_factory=lambda: np.ones(0))
    speed_ref: float = 1.0  # median normalized state speed while moving

    @staticmethod
    def channel_scales(arrays: list[np.ndarray]) -> np.ndarray:
        if not arrays:
            return np.ones(0)
        x = np.concatenate([a for a in arrays if len(a)], axis=0).astype(np.float64)
        scales = []
        for c in range(x.shape[1]):
            col = x[:, c]
            col = col[np.isfinite(col)]
            if col.size == 0:
                scales.append(1.0)
                continue
            q75, q25 = np.percentile(col, [75, 25])
            s = (q75 - q25) / 1.349
            scales.append(s if s > 1e-9 else (np.std(col) or 1.0))
        return np.asarray(scales)

    @classmethod
    def fit(cls, episodes: list[Episode]) -> RobotNorm:
        norm = cls(
            action_scale=cls.channel_scales([e.actions for e in episodes]),
            state_scale=cls.channel_scales([e.states for e in episodes]),
        )
        speeds = np.concatenate([norm.step_speed(e, "states") for e in episodes] or [np.zeros(1)])
        moving = speeds[speeds > np.percentile(speeds, 50)] if speeds.size else speeds
        norm.speed_ref = float(np.median(moving)) if moving.size else 1.0
        return norm

    def _scaled(self, ep: Episode, which: str) -> np.ndarray:
        x = ep.actions if which == "actions" else ep.states
        s = self.action_scale if which == "actions" else self.state_scale
        if s.size != x.shape[1]:
            s = np.ones(x.shape[1])
        return np.nan_to_num(x.astype(np.float64) / s)

    def step_speed(self, ep: Episode, which: str = "states") -> np.ndarray:
        """Normalized speed per native step (channel units per second), length T."""
        x = self._scaled(ep, which)
        if len(x) < 2:
            return np.zeros(len(x))
        v = np.linalg.norm(np.diff(x, axis=0), axis=1) * ep.fps
        return np.concatenate([v[:1], v])

    def interval_speed(
        self, ep: Episode, frame_idx: np.ndarray, which: str = "states"
    ) -> np.ndarray:
        """Mean normalized speed between consecutive cached frames, aligned to `frame_idx`."""
        x = self._scaled(ep, which)
        if len(frame_idx) < 2 or len(x) < 2:
            return np.zeros(len(frame_idx))
        idx = np.clip(frame_idx, 0, len(x) - 1)
        disp = np.linalg.norm(np.diff(x[idx], axis=0), axis=1)
        dt = np.maximum(np.diff(idx), 1) / ep.fps
        v = disp / dt
        return np.concatenate([v[:1], v])
