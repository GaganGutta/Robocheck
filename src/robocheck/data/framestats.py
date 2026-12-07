"""Cheap statistics computed on every decoded frame.

For each frame, at the stats resolution:
  mean, std      gray level in [0, 1]
  diff           mean absolute difference to the previous frame, in [0, 1]
  lap            variance of the Laplacian (sharpness)
  lap_blur[k]    variance of the Laplacian after a Gaussian blur of `sigmas_px[k]`

`lap_blur` exists so the blur fault can be injected exactly: a blurred frame's sharpness is
precomputed during the same decode pass instead of approximated afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def frame_stats(
    g: np.ndarray, prev: np.ndarray | None, sigmas_px: tuple[float, ...]
) -> tuple[float, float, float, float, list[float]]:
    mean, std = cv2.meanStdDev(g)
    diff = float(cv2.absdiff(g, prev).mean()) / 255.0 if prev is not None else float("nan")
    lap = float(cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F))[1][0, 0] ** 2)
    blurred = []
    for s in sigmas_px:
        b = cv2.GaussianBlur(g, (0, 0), s)
        blurred.append(float(cv2.meanStdDev(cv2.Laplacian(b, cv2.CV_32F))[1][0, 0] ** 2))
    return float(mean[0, 0]) / 255.0, float(std[0, 0]) / 255.0, diff, lap, blurred


@dataclass
class StatsAccumulator:
    sigmas_px: tuple[float, ...]
    sigmas_native: tuple[float, ...] = ()
    idx: list[int] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    diff: list[float] = field(default_factory=list)
    lap: list[float] = field(default_factory=list)
    lap_blur: list[list[float]] = field(default_factory=list)
    prev: np.ndarray | None = None

    def add(self, g: np.ndarray, idx: int) -> None:
        m, s, d, lap, lb = frame_stats(g, self.prev, self.sigmas_px)
        self.prev = g
        self.idx.append(idx)
        self.mean.append(m)
        self.std.append(s)
        self.diff.append(d)
        self.lap.append(lap)
        self.lap_blur.append(lb)

    def arrays(self) -> dict[str, np.ndarray]:
        diff = np.asarray(self.diff, np.float32)
        if diff.size > 1:
            diff[0] = diff[1]  # the first frame has no predecessor
        k = len(self.sigmas_px)
        return {
            "stat_idx": np.asarray(self.idx, np.int64),
            "stat_mean": np.asarray(self.mean, np.float32),
            "stat_std": np.asarray(self.std, np.float32),
            "stat_diff": np.nan_to_num(diff),
            "stat_lap": np.asarray(self.lap, np.float32),
            "stat_lap_blur": np.asarray(self.lap_blur, np.float32).reshape(-1, k),
        }


def stats_for_frames(frames: np.ndarray, sigmas_px: tuple[float, ...]) -> dict[str, np.ndarray]:
    """Stats for a stack of gray frames, one per native frame index (used by tests)."""
    acc = StatsAccumulator(sigmas_px)
    for i, g in enumerate(frames):
        acc.add(np.ascontiguousarray(g), i)
    return acc.arrays()
