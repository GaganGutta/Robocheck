"""Shared types for checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from robocheck.checks.signals import RobotNorm
from robocheck.data.episode import Episode


@dataclass
class CheckResult:
    """Output of one check on one episode.

    `score` is continuous and higher means more suspicious. The episode is flagged when
    score > threshold. Per-frame flags are keyed by stream (a camera name or "robot") and
    aligned with `frame_index`, the native frame index of each flag.
    """

    check: str
    score: float
    flag: bool
    frame_flags: dict[str, np.ndarray] = field(default_factory=dict)
    frame_index: dict[str, np.ndarray] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    applicable: bool = True

    def summary(self) -> dict[str, Any]:
        out = {"check": self.check, "score": self.score, "flag": self.flag}
        out["applicable"] = self.applicable
        out.update({f"d_{k}": v for k, v in self.details.items()})
        out["flagged_frames"] = int(sum(int(v.sum()) for v in self.frame_flags.values()))
        return out


@dataclass
class FitContext:
    """Dataset-level information every check may use while fitting and running."""

    norm: RobotNorm
    fps: float


class Check:
    """Base class. Subclasses set `name`, implement `run`, and may fit baselines.

    Fitting is streaming: `fit_begin`, then `fit_observe` for each clean tuning episode,
    then `fit_end`. Checks without a baseline keep the no-op defaults.
    """

    name: ClassVar[str] = "base"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.threshold = float(self.cfg.get("threshold", 0.0))

    def fit_begin(self, ctx: FitContext) -> None:
        self.ctx = ctx

    def fit_observe(self, ep: Episode) -> None:
        pass

    def fit_end(self) -> None:
        pass

    def fitted_state(self) -> dict[str, Any]:
        return {}

    def run(self, ep: Episode) -> CheckResult:
        raise NotImplementedError

    def result(self, score: float, **kwargs: Any) -> CheckResult:
        score = 0.0 if np.isnan(score) else float(score)  # +inf is allowed: a hard failure
        return CheckResult(self.name, score, score > self.threshold, **kwargs)

    def not_applicable(self, reason: str) -> CheckResult:
        return CheckResult(self.name, 0.0, False, details={"reason": reason}, applicable=False)
