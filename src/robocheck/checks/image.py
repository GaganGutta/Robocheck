"""Checks 1 to 3: blank frames, frozen frames, blur."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.signals import (
    frame_mean_std,
    laplacian_var,
    memo,
    motion_energy,
    robust_center_scale,
    runs,
)
from robocheck.data.episode import Episode


def _mean_std(ep: Episode, cam: str) -> tuple[np.ndarray, np.ndarray]:
    return memo(ep, f"meanstd:{cam}", lambda: frame_mean_std(ep.frames[cam].gray))


def _energy(ep: Episode, cam: str) -> np.ndarray:
    return memo(ep, f"energy:{cam}", lambda: motion_energy(ep.frames[cam].gray))


def _lapvar(ep: Episode, cam: str) -> np.ndarray:
    return memo(ep, f"lapvar:{cam}", lambda: laplacian_var(ep.frames[cam].gray))


class BlankCheck(Check):
    """Black or blank frames: low pixel mean with low variance, or almost no variance at all.

    Score: the largest fraction of blank cached frames over the episode's cameras.
    """

    name = "blank"

    def run(self, ep: Episode) -> CheckResult:
        dark_mean = float(self.cfg.get("dark_mean_max", 0.08))
        dark_std = float(self.cfg.get("dark_std_max", 0.04))
        uniform_std = float(self.cfg.get("uniform_std_max", 0.012))
        flags, index, details = {}, {}, {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            if len(fr.gray) == 0:
                continue
            m, s = _mean_std(ep, cam)
            blank = ((m < dark_mean) & (s < dark_std)) | (s < uniform_std)
            flags[cam], index[cam] = blank, fr.frame_idx
            frac = float(blank.mean())
            details[f"frac_{cam}"] = round(frac, 4)
            worst = max(worst, frac)
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)


class FrozenCheck(Check):
    """Consecutive frames that are nearly identical while the robot state says it is moving.

    Score: the longest frozen-while-moving stretch in seconds, over all cameras.
    """

    name = "frozen"

    def run(self, ep: Episode) -> CheckResult:
        diff_max = float(self.cfg.get("diff_max", 0.002))
        moving = float(self.cfg.get("moving_speed_rel", 0.5)) * self.ctx.norm.speed_ref
        flags, index, details = {}, {}, {}
        worst = 0.0
        for cam, fr in ep.frames.items():
            if len(fr.gray) < 2:
                continue
            e = _energy(ep, cam)
            v = self.ctx.norm.interval_speed(ep, fr.frame_idx, "states")
            frozen = (e < diff_max) & (v > moving)
            frozen[0] = False  # the first frame has no predecessor
            flags[cam], index[cam] = frozen, fr.frame_idx
            longest = 0.0
            for s, t in runs(frozen):
                # a run of n frozen intervals spans from the frame before it to its last frame
                longest = max(longest, (fr.frame_idx[t - 1] - fr.frame_idx[s - 1]) / ep.fps)
            details[f"longest_s_{cam}"] = round(longest, 3)
            worst = max(worst, longest)
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)


def group_key(cam: str, task: str, by_task: bool) -> str:
    return f"{cam}|{task}" if by_task else cam


class BlurCheck(Check):
    """Variance of the Laplacian, compared against a per-camera baseline.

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
        for cam in ep.frames:
            lv = np.log(_lapvar(ep, cam) + 1e-6)
            self._obs.setdefault(cam, []).append(lv)
            if self._by_task():
                self._obs.setdefault(group_key(cam, ep.task, True), []).append(lv)

    def fit_end(self) -> None:
        min_frames = int(self.cfg.get("min_baseline_frames", 200))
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
            if base is None or len(fr.gray) == 0:
                continue
            z = (np.log(_lapvar(ep, cam) + 1e-6) - base[0]) / base[1]
            blurry = z < -z_max
            flags[cam], index[cam] = blurry, fr.frame_idx
            frac = float(blurry.mean())
            details[f"frac_{cam}"] = round(frac, 4)
            details[f"median_z_{cam}"] = round(float(np.median(z)), 3)
            worst = max(worst, frac)
        if not flags:
            return self.not_applicable("no per-camera baseline")
        return self.result(worst, frame_flags=flags, frame_index=index, details=details)
