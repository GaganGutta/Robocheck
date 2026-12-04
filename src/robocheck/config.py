"""Load checks.yaml and resolve dataset definitions."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class DatasetSpec:
    """A named group of LeRobot repos that are checked and reported together."""

    name: str
    repos: tuple[str, ...]
    disabled_checks: tuple[str, ...] = ()
    overrides: dict[str, Any] = field(default_factory=dict)
    description: str = ""


class Config:
    def __init__(self, raw: dict[str, Any], root: Path) -> None:
        self.raw = raw
        self.root = root

    @classmethod
    def load(cls, path: str | Path) -> Config:
        path = Path(path).resolve()
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(raw, path.parent)

    def path(self, key: str) -> Path:
        value = Path(self.raw.get("paths", {}).get(key, key))
        return value if value.is_absolute() else self.root / value

    @property
    def data_root(self) -> Path:
        return self.path("data")

    @property
    def cache_root(self) -> Path:
        return self.path("cache")

    @property
    def reports_root(self) -> Path:
        return self.path("reports")

    def section(self, name: str, dataset: DatasetSpec | None = None) -> dict[str, Any]:
        """Top level section, with per-dataset overrides applied when given."""
        base = self.raw.get(name, {}) or {}
        if dataset is not None and name in dataset.overrides:
            return deep_merge(base, dataset.overrides[name])
        return copy.deepcopy(base)

    def check(self, name: str, dataset: DatasetSpec | None = None) -> dict[str, Any]:
        """Settings for one check, with per-dataset overrides applied."""
        return self.section("checks", dataset).get(name, {})

    def dataset(self, name_or_repo: str) -> DatasetSpec:
        """Resolve a dataset group from checks.yaml, or wrap a single Hub repo id."""
        groups = self.raw.get("datasets", {}) or {}
        if name_or_repo in groups:
            g = groups[name_or_repo]
            return DatasetSpec(
                name=name_or_repo,
                repos=tuple(g["repos"]),
                disabled_checks=tuple(g.get("disabled_checks", []) or []),
                overrides=g.get("overrides", {}) or {},
                description=" ".join(str(g.get("description", "")).split()),
            )
        if "/" in name_or_repo:
            return DatasetSpec(name=name_or_repo.replace("/", "__"), repos=(name_or_repo,))
        known = ", ".join(sorted(groups)) or "none"
        raise KeyError(f"Unknown dataset {name_or_repo!r}. Known groups: {known}.")
