"""Checks 1 to 3: blank frames, frozen frames, blur."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.signals import (
    memo,
    motion_energy,
    robust_center_scale,
    runs,
)
from robocheck.data.episode import Episode


def _energy(ep: Episode, cam: str) -> np.ndarray:
    """Motion energy between consecutive low resolution cached frames (idle / strips only)."""
    return memo(ep, f"energy:{cam}", lambda: motion_energy(ep.frames[cam].gray))


class BlankCheck(Check):
    """Black or blank frames: low mean with low spread, or almost no spread at all.

    Uses the per-frame stats, so every decoded frame is checked. Score: the largest fraction of
    blank frames over the episode's cameras.
    """

    name = "blank"

    def run(self, ep: Episode) -> CheckResult:
        dark_mean = float(self.cfg.get("dark_mean_max", 0.08))
        dark_std = float(self.cfg.get("dark_std_max", 0.04))
        uniform_std = float(self.cfg.get("uniform_std_max", 0.012))
        flags, index, details = {}, {}, {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            if len(fr.stat_mean) == 0:
                continue
            m, s = fr.stat_mean, fr.stat_std
            blank = ((m < dark_mean) & (s < dark_std)) | (s < uniform_std)
            flags[cam], index[cam] = blank, fr.stat_idx
            frac = float(blank.mean())
            details[f"frames_{cam}"] = int(blank.sum())
            worst = max(worst, frac)
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < 2:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


class FrozenCheck(Check):
    """Consecutive frames that are nearly identical while the robot state says it is moving.

    Uses the per-frame difference to the previous frame, so a freeze of a few frames is seen.
    Score: the longest frozen-while-moving stretch in seconds, over all cameras.
    """

    name = "frozen"

    def run(self, ep: Episode) -> CheckResult:
        diff_max = float(self.cfg.get("diff_max", 0.002))
        moving = float(self.cfg.get("moving_speed_rel", 0.5)) * self.ctx.norm.speed_ref
        win = max(1, int(round(float(self.cfg.get("speed_smooth_s", 0.1)) * ep.fps)))
        speed = smooth(self.ctx.norm.step_speed(ep, "states"), win)
        flags, index, details = {}, {}, {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            if len(fr.stat_diff) < 2:
                continue
            v = speed[np.clip(fr.stat_idx, 0, len(speed) - 1)] if len(speed) else np.zeros(1)
            frozen = (fr.stat_diff < diff_max) & (v > moving)
            frozen[0] = False  # the first frame has no predecessor
            flags[cam], index[cam] = frozen, fr.stat_idx
            longest = 0.0
            for s, t in runs(frozen):
                # n frozen frames repeat the frame before them: n frame intervals
                longest = max(longest, (fr.stat_idx[t - 1] - fr.stat_idx[s - 1]) / ep.fps)
            details[f"longest_s_{cam}"] = round(longest, 3)
            worst = max(worst, longest)
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)


def group_key(cam: str, task: str, by_task: bool) -> str:
    return f"{cam}|{task}" if by_task else cam


class BlurCheck(Check):
    """Variance of the Laplacian on every frame, compared against a per-camera baseline.

    A frame is blurry when log(Laplacian variance) sits more than `z_max` robust standard
    deviations below the median of that camera (optionally camera and task). Score: the
    largest fraction of blurry frames over the cameras.
    """

    name = "blur"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._obs: dict[str, list[np.ndarray]] = {}
        self.baseline: dict[str, tuple[float, float]] = {}

    def _by_task(self) -> bool:
        return bool(self.cfg.get("per_task", False))

    def fit_observe(self, ep: Episode) -> None:
        for cam, fr in ep.frames.items():
            lv = np.log(fr.stat_lap.astype(np.float64) + 1e-6)
            self._obs.setdefault(cam, []).append(lv)
            if self._by_task():
                self._obs.setdefault(group_key(cam, ep.task, True), []).append(lv)

    def fit_end(self) -> None:
        min_frames = int(self.cfg.get("min_baseline_frames", 500))
        for key, arrs in self._obs.items():
            x = np.concatenate(arrs)
            if x.size >= min_frames:
                self.baseline[key] = robust_center_scale(x)

    def fitted_state(self) -> dict[str, Any]:
        return {k: {"median_log_lapvar": m, "scale": s} for k, (m, s) in self.baseline.items()}

    def run(self, ep: Episode) -> CheckResult:
        z_max = float(self.cfg.get("z_max", 3.0))
        flags, index, details = {}, {}, {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            key = group_key(cam, ep.task, self._by_task())
            base = self.baseline.get(key) or self.baseline.get(cam)
            if base is None or len(fr.stat_lap) == 0:
                continue
            z = (np.log(fr.stat_lap.astype(np.float64) + 1e-6) - base[0]) / base[1]
            blurry = z < -z_max
            flags[cam], index[cam] = blurry, fr.stat_idx
            frac = float(blurry.mean())
            details[f"frac_{cam}"] = round(frac, 4)
            details[f"median_z_{cam}"] = round(float(np.median(z)), 3)
            worst = max(worst, frac)
        if not flags:
            return self.not_applicable("no per-camera baseline")
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)
