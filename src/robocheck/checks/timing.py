"""Check 5: dropped frames, timestamp gaps, fps drift, cameras out of sync."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.motion import window_means
from robocheck.data.episode import Episode


def missing_frames(t: np.ndarray, fps: float, gap_factor: float) -> tuple[int, np.ndarray]:
    """Frames missing from a time series that should be regular at `fps`.

    Returns the count and a boolean mask marking the sample right after each gap.
    """
    if len(t) < 2:
        return 0, np.zeros(len(t), bool)
    dt = np.diff(t)
    gap = dt > gap_factor / fps
    missing = np.where(gap, np.round(dt * fps) - 1, 0).clip(min=0)
    return int(missing.sum()), np.concatenate([[False], gap])


def best_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (in samples) that maximizes the correlation of x[t] with y[t + lag]."""
    n = min(len(x), len(y))
    x = x[:n] - x[:n].mean()
    y = y[:n] - y[:n].mean()
    best, best_c = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        a = x[max(0, -lag) : n - max(0, lag)]
        b = y[max(0, lag) : n - max(0, -lag)]
        if len(a) < 5:
            continue
        den = np.sqrt((a * a).sum() * (b * b).sum())
        c = float((a * b).sum() / den) if den > 0 else 0.0
        if c > best_c:
            best, best_c = lag, c
    return best, best_c


class TimingCheck(Check):
    """Timing problems, all expressed in seconds so they add up to one score.

    * missing frames: gaps in the data timestamps or the video presentation times
    * frame count mismatch between each video and the data table
    * fps drift: |median step - 1/fps| accumulated over the episode
    * non-monotonic or duplicate timestamps
    * camera sync: lag between each camera's image motion and the robot's joint speed, beyond
      that camera's tolerance. The tolerance is the `sync_quantile` of the lags seen on clean
      tuning episodes (at least `sync_tolerance_s`), because how well image motion tracks joint
      speed differs a lot between cameras.

    Score: the sum of these, in seconds.
    """

    name = "timing"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._lags: dict[str, list[float]] = {}
        self._estimates: dict[str, dict[str, list[float]]] = {}
        self.sync_tol: dict[str, float] = {}

    def camera_lags(self, ep: Episode) -> dict[str, tuple[float, float]]:
        """Per camera: (|lag| in seconds, correlation at that lag)."""
        return {
            cam: (abs(lag) * step_s, c) for cam, (lag, step_s, c) in self._lag_steps(ep).items()
        }

    def _lag_steps(self, ep: Episode) -> dict[str, tuple[int, float, float]]:
        """Per camera: (signed lag in windows, window length in seconds, correlation)."""
        max_lag_s = float(self.cfg.get("max_lag_s", 2.0))
        win = max(1, int(round(float(self.cfg.get("sync_window_s", 0.1)) * ep.fps)))
        n_win = int(np.ceil(len(ep.timestamps) / win))
        speed = window_means(
            self.ctx.norm.step_speed(ep, "states"), np.arange(len(ep.timestamps)), n_win, win
        )
        step_s = win / ep.fps
        out = {}
        for cam, fr in ep.frames.items():
            if len(fr.stat_diff) < 10 * win:
                continue
            motion = window_means(fr.stat_diff, fr.stat_idx, n_win, win)
            ok = np.isfinite(speed) & np.isfinite(motion)
            lag, c = best_lag(speed[ok], motion[ok], int(round(max_lag_s / step_s)))
            out[cam] = (lag, step_s, c)
        return out

    def fit_observe(self, ep: Episode) -> None:
        min_corr = float(self.cfg.get("sync_min_corr", 0.2))
        for cam, (lag, step_s, c) in self._lag_steps(ep).items():
            if c >= min_corr:
                self._lags.setdefault(cam, []).append(abs(lag) * step_s)
            # every estimate, kept or not, for the report: signed lag (positive: the image
            # moves after the joints) and the correlation at that lag
            est = self._estimates.setdefault(cam, {"lag_s": [], "corr": []})
            est["lag_s"].append(round(lag * step_s, 4))
            est["corr"].append(round(float(c), 4))

    def fit_end(self) -> None:
        base = float(self.cfg.get("sync_tolerance_s", 0.25))
        q = float(self.cfg.get("sync_quantile", 99.5))
        for cam, lags in self._lags.items():
            self.sync_tol[cam] = max(base, float(np.percentile(lags, q)))

    def fitted_state(self) -> dict[str, Any]:
        max_lag_s = float(self.cfg.get("max_lag_s", 2.0))
        min_corr = float(self.cfg.get("sync_min_corr", 0.2))
        summary = {}
        for cam, est in getattr(self, "_estimates", {}).items():
            lag, c = np.abs(np.asarray(est["lag_s"])), np.asarray(est["corr"])
            used = c >= min_corr
            edge = lag >= max_lag_s - 1e-6
            summary[cam] = {
                "n": int(len(lag)),
                "n_used": int(used.sum()),
                "frac_used": round(float(used.mean()), 4) if len(lag) else 0.0,
                "n_used_at_edge": int((used & edge).sum()),
                "frac_used_at_edge": round(float((used & edge).sum() / max(used.sum(), 1)), 4),
                "median_abs_lag_used_s": round(float(np.median(lag[used])), 3)
                if used.any()
                else 0.0,
                "median_corr": round(float(np.median(c)), 3) if len(c) else 0.0,
                "median_corr_at_edge": round(float(np.median(c[used & edge])), 3)
                if (used & edge).any()
                else 0.0,
            }
        return {
            "sync_tolerance_s": self.sync_tol,
            "sync_search_s": max_lag_s,
            "sync_min_corr": min_corr,
            "sync_summary": summary,
            "sync_estimates": getattr(self, "_estimates", {}),
        }

    def run(self, ep: Episode) -> CheckResult:
        gap_factor = float(self.cfg.get("gap_factor", 1.5))
        sync_tol = float(self.cfg.get("sync_tolerance_s", 0.25))
        min_corr = float(self.cfg.get("sync_min_corr", 0.2))
        fps = ep.fps
        ts = ep.timestamps.astype(np.float64)
        details: dict[str, Any] = {}

        n_missing, gap_mask = missing_frames(ts, fps, gap_factor)
        dt = np.diff(ts) if len(ts) > 1 else np.zeros(0)
        nonmono = int(np.sum(dt <= 0))
        drift = abs(float(np.median(dt)) - 1.0 / fps) * len(ts) if dt.size else 0.0
        details.update(data_missing=n_missing, data_nonmonotonic=nonmono)
        details["drift_s"] = round(drift, 4)

        video_missing = 0
        count_mismatch = 0
        for fr in ep.frames.values():
            m, _ = missing_frames(fr.pts, fps, gap_factor)
            video_missing = max(video_missing, m)
            count_mismatch = max(count_mismatch, abs(len(fr.pts) - len(ts)))
        details.update(video_missing=video_missing, count_mismatch=count_mismatch)

        sync_excess = 0.0
        for cam, (lag_s, c) in self.camera_lags(ep).items():
            details[f"lag_s_{cam}"] = round(lag_s, 3)
            if c >= min_corr:
                tol = getattr(self, "sync_tol", {}).get(cam, sync_tol)
                sync_excess = max(sync_excess, lag_s - tol)
        sync_excess = max(sync_excess, 0.0)
        details["sync_excess_s"] = round(sync_excess, 3)

        score = (n_missing + video_missing + count_mismatch + nonmono) / fps + drift + sync_excess
        flags = gap_mask | np.concatenate([[False], dt <= 0])
        return self.result(
            score,
            frame_flags={"robot": flags},
            frame_index={"robot": np.arange(len(ts))},
            details=details,
        )
