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
    * camera sync: lag between each camera's image motion and the robot's joint speed,
      beyond a tolerance (`sync_tolerance_s`)

    Score: the sum of these, in seconds.
    """

    name = "timing"

    def run(self, ep: Episode) -> CheckResult:
        gap_factor = float(self.cfg.get("gap_factor", 1.5))
        max_lag_s = float(self.cfg.get("max_lag_s", 2.0))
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
        win = max(1, int(round(float(self.cfg.get("sync_window_s", 0.1)) * fps)))
        n_win = int(np.ceil(len(ts) / win))
        speed = window_means(self.ctx.norm.step_speed(ep, "states"), np.arange(len(ts)), n_win, win)
        step_s = win / fps
        for cam, fr in ep.frames.items():
            if len(fr.stat_diff) < 10 * win:
                continue
            motion = window_means(fr.stat_diff, fr.stat_idx, n_win, win)
            ok = np.isfinite(speed) & np.isfinite(motion)
            lag, c = best_lag(speed[ok], motion[ok], int(round(max_lag_s / step_s)))
            lag_s = abs(lag) * step_s
            details[f"lag_s_{cam}"] = round(lag_s, 3)
            if c >= min_corr:
                sync_excess = max(sync_excess, lag_s - sync_tol)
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
