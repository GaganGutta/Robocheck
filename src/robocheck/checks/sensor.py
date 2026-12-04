"""Check 8: sensor anomalies on state and effort channels."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.signals import MAD_TO_STD, runs
from robocheck.data.episode import Episode


def median_filter(x: np.ndarray, half: int) -> np.ndarray:
    pad = np.pad(x, (half, half), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    return np.median(win, axis=1)


def repeat_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) spans where the value repeats exactly (length >= 2)."""
    same = np.concatenate([[False], np.diff(x) == 0])
    out = []
    for s, e in runs(same):
        out.append((s - 1, e))
    return out


class SensorCheck(Check):
    """Flatlined, clipped, spiking or non-finite state and effort signals.

    Per channel:
      * non-finite: NaN or inf samples
      * spikes: |x - running median| > `spike_k` times the channel's typical step size
      * flatline: a value repeats exactly for at least `flat_min_s`. For state channels paired
        with an action channel of the same name, only while the action keeps moving (a stuck
        joint; the last `follower_lag_s` of the run is ignored because the command leads).
        Otherwise, only when longer than `flat_factor` times the longest repeat seen on clean
        tuning data.
      * clipping: the signal sits at its episode maximum or minimum for `clip_min_frames` or
        more while the paired action goes beyond that value
    Score: seconds of the episode with any flagged sample.
    """

    name = "sensor"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._steps: dict[str, list[np.ndarray]] = {}
        self._repeat: dict[str, list[int]] = {}
        self.step_scale: dict[str, float] = {}
        self.typical_repeat: dict[str, int] = {}

    def channels(self, ep: Episode) -> list[tuple[str, np.ndarray, int | None]]:
        """(name, series, paired action column or None) for every state and effort channel."""
        out: list[tuple[str, np.ndarray, int | None]] = []
        pair = bool(self.cfg.get("pair_actions", True))
        a_names = list(ep.action_names)
        for i, n in enumerate(ep.state_names):
            j = a_names.index(n) if pair and n in a_names else None
            out.append((f"state.{n}", ep.states[:, i].astype(np.float64), j))
        if ep.effort is not None and self.cfg.get("use_effort", True):
            for i, n in enumerate(ep.state_names[: ep.effort.shape[1]]):
                out.append((f"effort.{n}", ep.effort[:, i].astype(np.float64), None))
        return out

    def fit_observe(self, ep: Episode) -> None:
        for name, x, _ in self.channels(ep):
            x = x[np.isfinite(x)]
            if x.size < 3:
                continue
            self._steps.setdefault(name, []).append(np.diff(x))
            longest = max((e - s for s, e in repeat_runs(x)), default=1)
            self._repeat.setdefault(name, []).append(longest)

    def fit_end(self) -> None:
        for name, steps in self._steps.items():
            d = np.concatenate(steps)
            mad = float(np.median(np.abs(d - np.median(d))) * MAD_TO_STD)
            self.step_scale[name] = mad if mad > 0 else float(np.std(d) or 1e-6)
        q = float(self.cfg.get("repeat_quantile", 99))
        for name, lengths in self._repeat.items():
            self.typical_repeat[name] = int(np.percentile(lengths, q))

    def fitted_state(self) -> dict[str, Any]:
        return {"step_scale": self.step_scale, "typical_repeat": self.typical_repeat}

    def run(self, ep: Episode) -> CheckResult:
        fps = ep.fps
        spike_k = float(self.cfg.get("spike_k", 12.0))
        half = int(self.cfg.get("spike_half_window", 2))
        flat_min = int(round(float(self.cfg.get("flat_min_s", 0.5)) * fps))
        flat_factor = float(self.cfg.get("flat_factor", 2.0))
        clip_min = int(self.cfg.get("clip_min_frames", 5))
        act_move = float(self.cfg.get("action_move_rel", 0.05))
        lag = int(round(float(self.cfg.get("follower_lag_s", 0.2)) * fps))
        skip_clip = [s.lower() for s in self.cfg.get("skip_clip_channels", ["gripper"])]
        # Grippers legitimately stall on a grasped object while the command keeps closing.
        skip_flat = [s.lower() for s in self.cfg.get("skip_flat_channels", ["gripper"])]
        a_scale = self.ctx.norm.action_scale

        any_flag = np.zeros(ep.length, bool)
        counts = {"nonfinite": 0, "spike": 0, "flatline": 0, "clip": 0}
        worst_channel: dict[str, int] = {}
        for name, x, j in self.channels(ep):
            flag = np.zeros(len(x), bool)
            bad = ~np.isfinite(x)
            counts["nonfinite"] += int(bad.sum())
            flag |= bad
            xf = np.where(bad, np.nan, x)
            if np.all(bad):
                any_flag |= flag
                continue
            # fill non-finite samples so the filters below stay defined
            idx = np.arange(len(x))
            xf = np.interp(idx, idx[~bad], xf[~bad])

            scale = self.step_scale.get(name)
            if scale:
                resid = np.abs(xf - median_filter(xf, half))
                spikes = (resid > spike_k * scale) & ~bad
                counts["spike"] += int(spikes.sum())
                flag |= spikes

            act = None
            if j is not None:
                act = np.nan_to_num(ep.actions[:, j].astype(np.float64))
            if not any(s in name.lower() for s in skip_flat):
                limit = max(flat_min, int(flat_factor * self.typical_repeat.get(name, 0)))
                for s, e in repeat_runs(xf):
                    if e - s < flat_min:
                        continue
                    if act is not None:
                        # Ignore the last `lag` frames: the follower trails the leader, so the
                        # command always starts moving a little before the state does.
                        sc = a_scale[j] if a_scale.size > j else 1.0
                        stuck = np.ptp(act[s : max(s + 1, e - lag)]) > act_move * sc
                    else:
                        stuck = e - s > limit
                    if stuck:
                        flag[s:e] = True
                        counts["flatline"] += e - s

            if act is not None and not any(s in name.lower() for s in skip_clip):
                sc = a_scale[j] if a_scale.size > j else 1.0
                margin = float(self.cfg.get("clip_margin_rel", 0.05)) * sc
                hi, lo = xf.max(), xf.min()
                for target, beyond in ((hi, act > hi + margin), (lo, act < lo - margin)):
                    at = np.isclose(xf, target, rtol=0, atol=1e-9)
                    for s, e in runs(at):
                        if e - s >= clip_min and beyond[s:e].mean() > 0.5:
                            flag[s:e] = True
                            counts["clip"] += e - s
            if flag.any():
                worst_channel[name] = int(flag.sum())
            any_flag |= flag

        details: dict[str, Any] = dict(counts)
        if worst_channel:
            details["worst_channel"] = max(worst_channel, key=worst_channel.get)
        return self.result(
            float(any_flag.sum()) / fps,
            frame_flags={"robot": any_flag},
            frame_index={"robot": np.arange(ep.length)},
            details=details,
        )
