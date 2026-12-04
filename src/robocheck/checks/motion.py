"""Check 4 (action/motion mismatch) and check 7 (idle or fake episodes)."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.image import _energy
from robocheck.checks.signals import is_wrist, memo
from robocheck.data.episode import Episode


def common_frame_idx(ep: Episode) -> np.ndarray:
    """Native frame indices cached for every camera."""
    idx = None
    for fr in ep.frames.values():
        idx = fr.frame_idx if idx is None else np.intersect1d(idx, fr.frame_idx)
    return np.zeros(0, np.int64) if idx is None else idx


def rescale(x: np.ndarray, floor: float, ref: float) -> np.ndarray:
    """Map the noise floor to 0 and the typical level to 1."""
    return (x - floor) / max(ref - floor, 1e-9)


def floor_and_ref(x: np.ndarray) -> tuple[float, float]:
    """Noise floor (5th percentile) and typical level (median) of a motion signal."""
    if x.size == 0:
        return 0.0, 1.0
    return float(np.percentile(x, 5)), float(np.median(x))


def image_motion(ep: Episode, idx: np.ndarray, refs: dict[str, tuple[float, float]]) -> np.ndarray:
    """Mean over cameras of rescaled motion energy (0 = that camera's noise floor,
    1 = its typical level)."""
    parts = []
    for cam, fr in ep.frames.items():
        if len(fr.gray) < 2 or cam not in refs:
            continue
        e = _energy(ep, cam)
        pos = np.searchsorted(fr.frame_idx, idx)
        pos = np.clip(pos, 0, len(e) - 1)
        parts.append(rescale(e[pos], *refs[cam]))
    return np.mean(parts, axis=0) if parts else np.zeros(len(idx))


class MotionMismatchCheck(Check):
    """The commanded actions and the images disagree about whether anything is moving.

    For each interval between cached frames we compare action motion and image motion, each
    rescaled so 0 is its noise floor and 1 its typical level on clean tuning data. An interval
    is a mismatch when one is high (> `high`) while the other is near its floor (< `low`).
    Score: fraction of mismatched intervals.
    """

    name = "motion_mismatch"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._a: list[np.ndarray] = []
        self._e: dict[str, list[np.ndarray]] = {}
        self.action_ref: tuple[float, float] = (0.0, 1.0)
        self.image_ref: dict[str, tuple[float, float]] = {}

    def action_motion(self, ep: Episode, idx: np.ndarray) -> np.ndarray:
        if self.cfg.get("action_kind", "position") == "velocity":
            x = np.nan_to_num(ep.actions.astype(np.float64))
            s = self.ctx.norm.action_scale
            x = x / (s if s.size == x.shape[1] else 1.0)
            return np.linalg.norm(x[np.clip(idx, 0, len(x) - 1)], axis=1)
        return self.ctx.norm.interval_speed(ep, idx, "actions")

    def fit_observe(self, ep: Episode) -> None:
        idx = common_frame_idx(ep)
        self._a.append(self.action_motion(ep, idx))
        for cam in ep.frames:
            if len(ep.frames[cam].gray) > 1:
                self._e.setdefault(cam, []).append(_energy(ep, cam))

    def fit_end(self) -> None:
        a = np.concatenate(self._a) if self._a else np.ones(1)
        self.action_ref = floor_and_ref(a)
        self.image_ref = {c: floor_and_ref(np.concatenate(v)) for c, v in self._e.items()}

    def fitted_state(self) -> dict[str, Any]:
        return {"action_ref": self.action_ref, "image_ref": self.image_ref}

    def run(self, ep: Episode) -> CheckResult:
        idx = common_frame_idx(ep)
        if len(idx) < 3:
            return self.not_applicable("too few cached frames")
        hi = float(self.cfg.get("high", 1.0))
        lo = float(self.cfg.get("low", 0.1))
        a = rescale(self.action_motion(ep, idx), *self.action_ref)
        e = image_motion(ep, idx, self.image_ref)
        robot_still_image_moves = (a < lo) & (e > hi)
        robot_moves_image_still = (a > hi) & (e < lo)
        mismatch = robot_still_image_moves | robot_moves_image_still
        mismatch[0] = False
        with np.errstate(invalid="ignore"):
            corr = np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(e)))[0, 1]
        details = {
            "frac_action_still_image_moving": round(float(robot_still_image_moves.mean()), 4),
            "frac_action_moving_image_still": round(float(robot_moves_image_still.mean()), 4),
            "spearman_action_image": round(float(corr), 3) if np.isfinite(corr) else None,
        }
        return self.result(
            float(mismatch.mean()),
            frame_flags={"robot": mismatch},
            frame_index={"robot": idx},
            details=details,
        )


def _path_length(ep: Episode, check: Check) -> float:
    v = check.ctx.norm.step_speed(ep, "states")
    return float(np.sum(v) / ep.fps)


def _scene_change(ep: Episode, cams: list[str]) -> float:
    """Mean absolute gray difference between the first and last cached frames of static
    cameras, averaged over the first and last half second to smooth noise."""

    def compute() -> float:
        vals = []
        for cam in cams:
            g = ep.frames[cam].gray
            if len(g) < 2:
                continue
            k = max(1, min(len(g) // 10, 5))
            first = g[:k].astype(np.float32).mean(axis=0)
            last = g[-k:].astype(np.float32).mean(axis=0)
            vals.append(float(np.abs(last - first).mean() / 255.0))
        return float(np.mean(vals)) if vals else 0.0

    return memo(ep, "scene_change:" + ",".join(cams), compute)


class IdleCheck(Check):
    """Idle or fake episodes: too short, almost no motion, or no visible task progress.

    Each episode is compared with the typical value for its task (or the whole dataset when the
    task has fewer than `min_group` tuning episodes):
      duration ratio, total joint path ratio, and static-camera scene change ratio.
    Score: the largest shortfall, 1 - ratio, clipped to [0, 1].
    """

    name = "idle"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._rows: list[tuple[str, float, float, float]] = []
        self.typical: dict[str, dict[str, float]] = {}

    def static_cameras(self, ep: Episode) -> list[str]:
        listed = self.cfg.get("static_cameras")
        if listed:
            return [c for c in listed if c in ep.frames]
        return [c for c in ep.frames if not is_wrist(c)]

    def features(self, ep: Episode) -> tuple[float, float, float]:
        return (
            ep.duration_s,
            _path_length(ep, self),
            _scene_change(ep, self.static_cameras(ep)),
        )

    def fit_observe(self, ep: Episode) -> None:
        self._rows.append((ep.task, *self.features(ep)))

    def fit_end(self) -> None:
        min_group = int(self.cfg.get("min_group", 5))
        names = ("duration_s", "path", "scene_change")
        arr = np.array([r[1:] for r in self._rows], np.float64).reshape(-1, 3)
        self.typical["*"] = {n: float(np.median(arr[:, i])) for i, n in enumerate(names)}
        for task in {r[0] for r in self._rows}:
            sel = np.array([r[0] == task for r in self._rows])
            if sel.sum() >= min_group:
                sub = arr[sel]
                self.typical[task] = {n: float(np.median(sub[:, i])) for i, n in enumerate(names)}

    def fitted_state(self) -> dict[str, Any]:
        return self.typical

    def run(self, ep: Episode) -> CheckResult:
        ref = self.typical.get(ep.task) or self.typical.get("*")
        if ref is None:
            return self.not_applicable("not fitted")
        dur, path, change = self.features(ep)
        ratios = {
            "duration": dur / max(ref["duration_s"], 1e-9),
            "motion": path / max(ref["path"], 1e-9),
            "scene_change": change / max(ref["scene_change"], 1e-9),
        }
        shortfall = {k: float(np.clip(1.0 - v, 0.0, 1.0)) for k, v in ratios.items()}
        worst = max(shortfall, key=shortfall.get)
        details: dict[str, Any] = {f"ratio_{k}": round(float(v), 3) for k, v in ratios.items()}
        details["worst"] = worst
        details["reference"] = "task" if ep.task in self.typical else "dataset"
        return self.result(shortfall[worst], details=details)
