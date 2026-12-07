"""Check 4 (action/motion mismatch) and check 7 (idle or fake episodes)."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.signals import is_wrist, memo
from robocheck.data.episode import Episode


def window_means(x: np.ndarray, idx: np.ndarray, n_windows: int, win: int) -> np.ndarray:
    """Mean of x over consecutive windows of `win` native frames (NaN for empty windows)."""
    if n_windows == 0:
        return np.zeros(0)
    bins = np.clip(np.asarray(idx) // win, 0, n_windows - 1)
    sums = np.bincount(bins, weights=np.asarray(x, np.float64), minlength=n_windows)
    counts = np.bincount(bins, minlength=n_windows)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def rescale(x: np.ndarray, floor: float, ref: float) -> np.ndarray:
    """Map the noise floor to 0 and the typical level to 1."""
    return (x - floor) / max(ref - floor, 1e-9)


def floor_and_ref(x: np.ndarray) -> tuple[float, float]:
    """Noise floor (5th percentile) and typical level (median) of a motion signal."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    return float(np.percentile(x, 5)), float(np.median(x))


def action_step_motion(ep: Episode, check: Check) -> np.ndarray:
    """Per-step commanded motion: speed of position targets, or size of velocity commands."""
    if check.cfg.get("action_kind", "position") == "velocity":
        x = np.nan_to_num(ep.actions.astype(np.float64))
        s = check.ctx.norm.action_scale
        x = x / (s if s.size == x.shape[1] else 1.0)
        return np.linalg.norm(x, axis=1)
    return check.ctx.norm.step_speed(ep, "actions")


class MotionMismatchCheck(Check):
    """The commanded actions and the images disagree about whether anything is moving.

    The episode is cut into windows of `window_s`. In each window, action motion (mean
    commanded speed) and image motion (mean per-frame difference, every frame, averaged over
    cameras) are rescaled so 0 is the noise floor and 1 the typical level on clean tuning data.
    A window is a mismatch when one is high (> `high`) while the other is near its floor
    (< `low`).

    When actions are joint position targets for the same joints as the state (`tracking`),
    a window is also a mismatch when the commands stop matching the joints: the mean distance
    between action and state, after removing each joint's constant leader/follower offset and
    dividing by the joint's spread, exceeds `tracking_k` times its clean `tracking_quantile`.
    Comparing motion magnitudes alone cannot see actions that are corrupted but still move.

    Score: fraction of mismatched windows.
    """

    name = "motion_mismatch"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._a: list[np.ndarray] = []
        self._e: dict[str, list[np.ndarray]] = {}
        self.action_ref: tuple[float, float] = (0.0, 1.0)
        self.image_ref: dict[str, tuple[float, float]] = {}
        self._track: list[np.ndarray] = []
        self.track_ref: float | None = None

    def tracking_error(self, ep: Episode) -> np.ndarray | None:
        """Per-window tracking distance between position commands and joint states."""
        if not self.cfg.get("tracking", True) or self.cfg.get("action_kind") == "velocity":
            return None
        a_names = list(ep.action_names)
        cols = [
            (a_names.index(n), i)
            for i, n in enumerate(ep.state_names)
            if n in a_names and "gripper" not in n.lower()
        ]
        if not cols:
            return None
        s_scale = self.ctx.norm.state_scale
        parts = []
        for j, i in cols:
            a = np.nan_to_num(ep.actions[:, j].astype(np.float64))
            x = np.nan_to_num(ep.states[:, i].astype(np.float64))
            sc = s_scale[i] if s_scale.size > i and s_scale[i] > 0 else 1.0
            parts.append(np.abs(a - np.median(a - x) - x) / sc)
        win, n = self._win(ep)
        return window_means(np.mean(parts, axis=0), np.arange(ep.length), n, win)

    def _win(self, ep: Episode) -> tuple[int, int]:
        win = max(1, int(round(float(self.cfg.get("window_s", 0.2)) * ep.fps)))
        return win, int(np.ceil(ep.length / win))

    def signals(self, ep: Episode) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        win, n = self._win(ep)
        a = window_means(action_step_motion(ep, self), np.arange(ep.length), n, win)
        e = {
            cam: window_means(fr.stat_diff, fr.stat_idx, n, win)
            for cam, fr in ep.frames.items()
            if len(fr.stat_diff) > 1
        }
        return a, e

    def fit_observe(self, ep: Episode) -> None:
        a, e = self.signals(ep)
        self._a.append(a)
        for cam, x in e.items():
            self._e.setdefault(cam, []).append(x)
        t = self.tracking_error(ep)
        if t is not None:
            self._track.append(t[np.isfinite(t)])

    def fit_end(self) -> None:
        a = np.concatenate(self._a) if self._a else np.ones(1)
        self.action_ref = floor_and_ref(a)
        self.image_ref = {c: floor_and_ref(np.concatenate(v)) for c, v in self._e.items()}
        if self._track:
            q = float(self.cfg.get("tracking_quantile", 99))
            self.track_ref = float(np.percentile(np.concatenate(self._track), q))

    def fitted_state(self) -> dict[str, Any]:
        return {
            "action_ref": self.action_ref,
            "image_ref": self.image_ref,
            "tracking_ref": self.track_ref,
        }

    def run(self, ep: Episode) -> CheckResult:
        a_raw, e_raw = self.signals(ep)
        if len(a_raw) < 3 or not e_raw:
            return self.not_applicable("episode too short")
        hi = float(self.cfg.get("high", 1.0))
        lo = float(self.cfg.get("low", 0.1))
        a = rescale(a_raw, *self.action_ref)
        parts = [rescale(x, *self.image_ref[c]) for c, x in e_raw.items() if c in self.image_ref]
        e = np.nanmean(parts, axis=0) if parts else np.zeros(len(a))
        valid = np.isfinite(a) & np.isfinite(e)
        robot_still_image_moves = valid & (a < lo) & (e > hi)
        robot_moves_image_still = valid & (a > hi) & (e < lo)
        mismatch = robot_still_image_moves | robot_moves_image_still
        tracking_off = np.zeros(len(a), bool)
        t = self.tracking_error(ep) if self.track_ref else None
        if t is not None and len(t) == len(a):
            k = float(self.cfg.get("tracking_k", 2.0))
            tracking_off = np.isfinite(t) & (t > k * self.track_ref)
            mismatch = mismatch | tracking_off
        n = max(int(valid.sum()), 1)
        with np.errstate(invalid="ignore"):
            ra = np.argsort(np.argsort(a[valid]))
            rb = np.argsort(np.argsort(e[valid]))
            corr = np.corrcoef(ra, rb)[0, 1] if valid.sum() > 2 else np.nan
        win, _ = self._win(ep)
        details = {
            "frac_action_still_image_moving": round(float(robot_still_image_moves.sum() / n), 4),
            "frac_action_moving_image_still": round(float(robot_moves_image_still.sum() / n), 4),
            "spearman_action_image": round(float(corr), 3) if np.isfinite(corr) else None,
            "frac_commands_not_tracked": round(float(tracking_off.sum() / n), 4),
        }
        return self.result(
            float(mismatch.sum() / n),
            frame_flags={"robot": mismatch},
            frame_index={"robot": np.arange(len(mismatch)) * win},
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
