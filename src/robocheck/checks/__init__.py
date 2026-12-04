"""The eight checks and a registry to build them from checks.yaml."""

from __future__ import annotations

from robocheck.checks.base import Check, CheckResult, FitContext
from robocheck.checks.drift import CameraDriftCheck, Embedder
from robocheck.checks.image import BlankCheck, BlurCheck, FrozenCheck
from robocheck.checks.motion import IdleCheck, MotionMismatchCheck
from robocheck.checks.sensor import SensorCheck
from robocheck.checks.timing import TimingCheck
from robocheck.config import Config, DatasetSpec

REGISTRY: dict[str, type[Check]] = {
    c.name: c
    for c in (
        BlankCheck,
        FrozenCheck,
        BlurCheck,
        MotionMismatchCheck,
        TimingCheck,
        CameraDriftCheck,
        IdleCheck,
        SensorCheck,
    )
}


def build_checks(cfg: Config, spec: DatasetSpec, embedder: Embedder | None = None) -> list[Check]:
    checks: list[Check] = []
    for name, cls in REGISTRY.items():
        settings = cfg.check(name, spec)
        if name in spec.disabled_checks or settings.get("enabled", True) is False:
            continue
        if cls is CameraDriftCheck:
            checks.append(CameraDriftCheck(settings, embedder))
        else:
            checks.append(cls(settings))
    return checks


__all__ = ["REGISTRY", "Check", "CheckResult", "FitContext", "build_checks"]
