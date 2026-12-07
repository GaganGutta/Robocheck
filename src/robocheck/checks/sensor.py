"""Check 8: sensor anomalies on state and effort channels."""

from __future__ import annotations

from typing import Any

import numpy as np

from robocheck.checks.base import Check, CheckResult
from robocheck.checks.signals import runs
from robocheck.data.episode import Episode


def median_filter(x: np.ndarray, half: int) -> np.ndarray:
    pad = np.pad(x, (half, half), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    return np.median(win, axis=1)


def repeat_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) spans where the value repeats exactly (length >= 2)."""
    same = np.concatenate([[False], np.diff(x) == 0])
    return [(s - 1, e) for s, e in runs(same)]


def _fill(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x), bad
    idx = np.arange(len(x))
    return np.interp(idx, idx[~bad], x[~bad]), bad


KINDS = ("spike", "flatline", "clip")


class SensorCheck(Check):
    """Flatlined, clipped, spiking or non-finite state and effort signals.

    Every threshold is calibrated per channel on clean tuning episodes, so a channel's normal
    behaviour (encoder ticks, a follower that lags its leader, a gripper resting on an object)
    is not flagged:

      * non-finite: NaN or inf samples
      * spikes: |x - running median| above `spike_k` times the channel's
        `resid_quantile` residual on clean data
      * flatline: a value repeats exactly for at least `flat_min_s`. For a state channel paired
        with an action channel of the same name, only while the command keeps moving by more
        than `flat_factor` times the movement seen during clean repeats (the follower's deadband;
        the last `follower_lag_s` of a run is ignored). Unpaired channels: only when the run is
        longer than `flat_factor` times the longest clean repeat.
      * clipping: the state sits at its episode maximum or minimum for `clip_min_frames` or
        more while the command, corrected for the episode's constant leader/follower offset,
        goes beyond it by more than `clip_factor` times the clean tracking residual
    Score: any non-finite sample scores infinity, since a NaN is never valid. Otherwise the
    worst of the other three, each as its count of flagged samples divided by the
    `ref_quantile` count over clean tuning episodes (at least one sample). Short events such
    as a single spike are not drowned out by the longer flatlines that clean data also has.
    """

    name = "sensor"

    def fit_begin(self, ctx) -> None:
        super().fit_begin(ctx)
        self._resid: dict[str, list[np.ndarray]] = {}
        self._repeat: dict[str, list[int]] = {}
        self._deadband: dict[str, list[float]] = {}
        self._track: dict[str, list[np.ndarray]] = {}
        self.resid_scale: dict[str, float] = {}
        self.typical_repeat: dict[str, int] = {}
        self.deadband: dict[str, float] = {}
        self.track_scale: dict[str, float] = {}
        self.ref: dict[str, float] = {}
        self._tune: list[tuple[list, float]] = []

    def channels(self, ep: Episode) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
        """(name, series, paired action series or None) for every state and effort channel."""
        out: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        pair = bool(self.cfg.get("pair_actions", True))
        a_names = list(ep.action_names)
        for i, n in enumerate(ep.state_names):
            act = None
            if pair and n in a_names:
                act = np.nan_to_num(ep.actions[:, a_names.index(n)].astype(np.float64))
            out.append((f"state.{n}", ep.states[:, i].astype(np.float64), act))
        if ep.effort is not None and self.cfg.get("use_effort", True):
            for i, n in enumerate(ep.state_names[: ep.effort.shape[1]]):
                out.append((f"effort.{n}", ep.effort[:, i].astype(np.float64), None))
        return out

    def _lag(self, ep: Episode) -> int:
        return int(round(float(self.cfg.get("follower_lag_s", 0.2)) * ep.fps))

    def _flat_min(self, ep: Episode) -> int:
        return int(round(float(self.cfg.get("flat_min_s", 0.5)) * ep.fps))

    def fit_observe(self, ep: Episode) -> None:
        half = int(self.cfg.get("spike_half_window", 2))
        lag, flat_min = self._lag(ep), self._flat_min(ep)
        chans = self.channels(ep)
        self._tune.append((chans, ep.fps))
        for name, x, act in chans:
            xf, bad = _fill(x)
            if bad.all() or len(xf) < 5:
                continue
            self._resid.setdefault(name, []).append(np.abs(xf - median_filter(xf, half)))
            reps = repeat_runs(xf)
            self._repeat.setdefault(name, []).append(max((e - s for s, e in reps), default=1))
            if act is not None:
                bias = float(np.median(act - xf))
                self._track.setdefault(name, []).append(np.abs(act - bias - xf))
                for s, e in reps:
                    if e - s >= flat_min:
                        self._deadband.setdefault(name, []).append(
                            float(np.ptp(act[s : max(s + 1, e - lag)]))
                        )

    def fit_end(self) -> None:
        rq = float(self.cfg.get("resid_quantile", 99.9))
        q = float(self.cfg.get("repeat_quantile", 99))
        for name, arrs in self._resid.items():
            r = np.concatenate(arrs)
            scale = float(np.percentile(r, rq)) or float(np.max(r))
            if scale > 0:  # a channel with no clean residual at all gets no spike test
                self.resid_scale[name] = scale
        for name, lengths in self._repeat.items():
            self.typical_repeat[name] = int(np.percentile(lengths, q))
        for name, vals in self._deadband.items():
            self.deadband[name] = float(np.percentile(vals, q))
        for name, arrs in self._track.items():
            self.track_scale[name] = float(np.percentile(np.concatenate(arrs), q))
        # second pass: how much of each anomaly type clean episodes show with these scales
        rq_ep = float(self.cfg.get("ref_quantile", 99))
        amounts = [self._scan(chans, fps)[0] for chans, fps in self._tune]
        for kind in KINDS:
            vals = [a[kind] for a in amounts] or [0]
            self.ref[kind] = max(1.0, float(np.percentile(vals, rq_ep)))
        self._tune = []
        self._resid, self._repeat, self._deadband, self._track = {}, {}, {}, {}

    def fitted_state(self) -> dict[str, Any]:
        return {
            "resid_scale": self.resid_scale,
            "typical_repeat": self.typical_repeat,
            "deadband": self.deadband,
            "track_scale": self.track_scale,
            "ref": self.ref,
        }

    def _lag_frames(self, fps: float) -> int:
        return int(round(float(self.cfg.get("follower_lag_s", 0.2)) * fps))

    def _scan(
        self, chans: list[tuple[str, np.ndarray, np.ndarray | None]], fps: float
    ) -> tuple[dict[str, int], np.ndarray, dict[str, int]]:
        """Flagged sample counts per anomaly type, the per-sample flag, and counts per channel."""
        spike_k = float(self.cfg.get("spike_k", 3.0))
        half = int(self.cfg.get("spike_half_window", 2))
        flat_min = int(round(float(self.cfg.get("flat_min_s", 0.5)) * fps))
        lag = self._lag_frames(fps)
        flat_factor = float(self.cfg.get("flat_factor", 2.0))
        clip_min = int(self.cfg.get("clip_min_frames", 5))
        clip_factor = float(self.cfg.get("clip_factor", 2.0))
        skip_clip = [s.lower() for s in self.cfg.get("skip_clip_channels", ["gripper"])]
        skip_flat = [s.lower() for s in self.cfg.get("skip_flat_channels", ["gripper"])]

        length = len(chans[0][1]) if chans else 0
        any_flag = np.zeros(length, bool)
        counts = {"nonfinite": 0, "spike": 0, "flatline": 0, "clip": 0}
        per_channel: dict[str, int] = {}
        for name, x, act in chans:
            flag = np.zeros(len(x), bool)
            xf, bad = _fill(x)
            counts["nonfinite"] += int(bad.sum())
            flag |= bad
            if bad.all():
                any_flag |= flag
                continue

            scale = self.resid_scale.get(name)
            if scale:
                spikes = (np.abs(xf - median_filter(xf, half)) > spike_k * scale) & ~bad
                counts["spike"] += int(spikes.sum())
                flag |= spikes

            if not any(s in name.lower() for s in skip_flat):
                for s, e in repeat_runs(xf):
                    if e - s < flat_min:
                        continue
                    if act is not None:
                        moved = float(np.ptp(act[s : max(s + 1, e - lag)]))
                        stuck = moved > flat_factor * self.deadband.get(name, 0.0) and moved > 0
                    else:
                        stuck = e - s > flat_factor * self.typical_repeat.get(name, 0)
                    if stuck:
                        flag[s:e] = True
                        counts["flatline"] += e - s

            if act is not None and not any(s in name.lower() for s in skip_clip):
                bias = float(np.median(act - xf))
                over = act - bias - xf
                margin = clip_factor * self.track_scale.get(name, 0.0)
                hi, lo = xf.max(), xf.min()
                for target, beyond in ((hi, over > margin), (lo, -over > margin)):
                    at = np.isclose(xf, target, rtol=0, atol=1e-9)
                    for s, e in runs(at):
                        if e - s >= clip_min and beyond[s:e].mean() > 0.5:
                            flag[s:e] = True
                            counts["clip"] += e - s
            if flag.any():
                per_channel[name] = int(flag.sum())
            any_flag |= flag

        return counts, any_flag, per_channel

    def run(self, ep: Episode) -> CheckResult:
        counts, any_flag, per_channel = self._scan(self.channels(ep), ep.fps)
        if counts["nonfinite"]:
            score = float("inf")
        else:
            ref = getattr(self, "ref", {})
            score = max(counts[k] / ref.get(k, 1.0) for k in KINDS)
        details: dict[str, Any] = dict(counts)
        details["flagged_s"] = round(float(any_flag.sum()) / ep.fps, 3)
        if per_channel:
            details["worst_channel"] = max(per_channel, key=per_channel.get)
        return self.result(
            score,
            frame_flags={"robot": any_flag},
            frame_index={"robot": np.arange(ep.length)},
            details=details,
        )
