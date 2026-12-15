"""Render README.md from docs/README.template.md and the report folders.

Every number in the README comes from a placeholder that this module fills from a results.json,
the bench json, checks.yaml or a labels file. The template's own prose carries no digits (a
test enforces this), so a number can only reach the README by being computed by the repo.

Placeholders:
  {{A:path.to.value|fmt}}   value from the results.json of the report aliased A
  {{cfg:path.to.value|fmt}} value from checks.yaml
  {{bench:A:path|fmt}}      value from reports/bench/<dataset of A>.json
  {{A:path - path|fmt}}     one value from A's results.json minus another
  {{cache:A:path|fmt}}      value from the decode cache manifest of A's dataset
  {{fitted:A:path|fmt}}     value from A's fitted_state.json (baselines fitted on tuning data)
  {{top:A:check:n}}         the n real episodes with the highest score for one check
  {{slices:A:check:kind}}   recall of one check by slice (from slices.csv), one row per slice
  {{table:A:name}}          a generated table (see TABLES)
  {{figure:A:file}}         copy reports/<A>/figures/<file> to docs/figures/<A>/ and link it
  {{strips:A}}              every failure strip of A, with captions
  {{verification:A}}        verification table from labels/<dataset of A>/verification.csv
  {{vcount:A:col=value,...}} rows of that verification.csv matching every col=value pair
fmt: an f-string format spec (".2f", "d"), "pct" / "pct1" for percentages, or "min" for seconds
shown as minutes.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from robocheck.config import Config
from robocheck.report import markdown

TOKEN = re.compile(r"\{\{(.+?)\}\}")

TABLES: dict[str, Callable[[dict[str, Any]], str]] = {
    "synthetic": markdown.synthetic_table,
    "by_fault": markdown.by_fault_table,
    "thresholds": markdown.thresholds_table,
    "real": markdown.real_table,
    "callouts": markdown.callout_table,
    "ship": markdown.ship_table,
    "labeled": markdown.labeled_table,
    "reference": markdown.reference_table,
}


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(obj, dict):
            obj = obj[part]
        elif isinstance(obj, list):
            obj = obj[int(part)]
        else:
            raise KeyError(path)
    return obj


def _fmt(value: Any, fmt: str) -> str:
    if fmt == "pct":
        return f"{float(value) * 100:.0f}%"
    if fmt == "pct1":
        return f"{float(value) * 100:.1f}%"
    if fmt == "min":
        return f"{float(value) / 60:.1f} min"
    if fmt:
        return format(value, fmt)
    return str(value)


class Renderer:
    def __init__(self, cfg: Config, reports: dict[str, Path], docs: Path) -> None:
        self.cfg = cfg
        self.reports = reports
        self.docs = docs
        self.results = {
            alias: json.loads((d / "results.json").read_text(encoding="utf-8"))
            for alias, d in reports.items()
        }

    def bench(self, alias: str) -> dict[str, Any]:
        name = self.results[alias]["dataset"]
        path = self.cfg.reports_root / "bench" / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def slices(self, alias: str, check: str, kind: str) -> str:
        from robocheck.faults.inject import STRENGTHS

        df = pd.read_csv(self.reports[alias] / "slices.csv")
        d = df[(df["check"] == check) & (df["slice_kind"] == kind) & (df["metric"] == "recall")]
        rows = [f"| {kind} | " + " | ".join(STRENGTHS) + " |", "|---" * (len(STRENGTHS) + 1) + "|"]
        for name, g in d.groupby("slice", sort=True):
            cells = []
            for st in STRENGTHS:
                e = g[g["strength"] == st]
                if e.empty:
                    cells.append("n/a")
                    continue
                e = e.iloc[0]
                cells.append(f"{e['value']:.2f} [{e['low']:.2f}, {e['high']:.2f}], n={int(e['n'])}")
            rows.append(f"| {name} | " + " | ".join(cells) + " |")
        return "\n".join(rows)

    def top(self, alias: str, check: str, n: int) -> str:
        df = pd.read_csv(self.reports[alias] / "results_long.csv.gz")
        r = df[(df["kind"] == "real") & (df["check"] == check)]
        r = r.sort_values("score", ascending=False).head(n)
        rows = [
            "| Episode | Split | Duration (s) | Score | Threshold | Flagged | Details |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, e in r.iterrows():
            details = ", ".join(f"{k}={v}" for k, v in json.loads(e["details"]).items())
            rows.append(
                f"| `{e['uid']}` | {e['split']} | {e['duration_s']:.2f} | {e['score']:.3g} | "
                f"{e['threshold']:.3g} | {'yes' if e['flag'] else 'no'} | {details} |"
            )
        return "\n".join(rows)

    def fitted(self, alias: str) -> dict[str, Any]:
        path = self.reports[alias] / "fitted_state.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def cache(self, alias: str) -> dict[str, Any]:
        name = self.results[alias]["dataset"]
        path = self.cfg.cache_root / name / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def figure(self, alias: str, file: str) -> str:
        src = self.reports[alias] / "figures" / file
        dst = self.docs / "figures" / alias / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return f"![{file}](docs/figures/{alias}/{file})"

    def strips(self, alias: str) -> str:
        out = []
        for s in self.results[alias].get("strips", []):
            what = "injected " + s["fault"] if s["kind"] == "synthetic" else "real episode"
            task = s.get("task")
            task = task if isinstance(task, str) and task.strip() else "(no task text)"
            out.append(f"**{s['check']}**, `{s['uid']}` ({what}, task: {task})\n")
            out.append(self.figure(alias, s["path"]) + "\n")
        return "\n".join(out) or "_No flagged episodes to show._"

    def _verification_path(self, alias: str) -> Path:
        return self.cfg.root / "labels" / self.results[alias]["dataset"] / "verification.csv"

    def vcount(self, alias: str, query: str) -> str:
        df = pd.read_csv(self._verification_path(alias))
        mask = pd.Series(True, index=df.index)
        for pair in query.split(","):
            col, _, value = pair.partition("=")
            mask &= df[col.strip()].astype(str) == value.strip()
        return str(int(mask.sum()))

    def verification(self, alias: str) -> str:
        path = self._verification_path(alias)
        if not path.exists():
            return "_Verification not run yet._"
        df = pd.read_csv(path)
        cols = [
            c
            for c in ("episode_index", "raw_outcome", "reward_flag", "visual", "confirmed", "note")
            if c in df.columns
        ]
        rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df[cols].itertuples(index=False):
            rows.append("| " + " | ".join(str(v) for v in r) + " |")
        return "\n".join(rows)

    def faults_table(self) -> str:
        from robocheck.faults.inject import FAULTS, STRENGTHS

        fcfg = self.cfg.raw.get("faults", {})
        rows = ["| Fault | Target check | " + " | ".join(STRENGTHS) + " |", "|---|---|---|---|---|"]
        for name, spec in FAULTS.items():
            if name not in fcfg:
                continue
            cells = [", ".join(f"{k} {v}" for k, v in fcfg[name][s].items()) for s in STRENGTHS]
            rows.append(f"| {name} | {spec.target} | " + " | ".join(cells) + " |")
        return "\n".join(rows)

    def resolve(self, token: str) -> str:
        body, _, fmt = token.partition("|")
        parts = body.split(":")
        kind = parts[0]
        if kind == "faults_table":
            return self.faults_table()
        if kind == "table":
            return TABLES[parts[2]](self.results[parts[1]])
        if kind == "figure":
            return self.figure(parts[1], parts[2])
        if kind == "strips":
            return self.strips(parts[1])
        if kind == "verification":
            return self.verification(parts[1])
        if kind == "vcount":
            return self.vcount(parts[1], ":".join(parts[2:]))
        if kind == "cfg":
            return _fmt(_get(self.cfg.raw, parts[1]), fmt)
        if kind == "bench":
            return _fmt(_get(self.bench(parts[1]), parts[2]), fmt)
        if kind == "cache":
            return _fmt(_get(self.cache(parts[1]), parts[2]), fmt)
        if kind == "slices":
            return self.slices(parts[1], parts[2], parts[3])
        if kind == "top":
            return self.top(parts[1], parts[2], int(parts[3]))
        if kind == "fitted":
            return _fmt(_get(self.fitted(parts[1]), parts[2]), fmt)
        if kind in self.results:
            a, _, b = parts[1].partition(" - ")
            value = _get(self.results[kind], a.strip())
            if b:  # "A:x - y": one result value minus another, e.g. run time without decoding
                value = float(value) - float(_get(self.results[kind], b.strip()))
            return _fmt(value, fmt)
        raise KeyError(f"unknown placeholder {{{{{token}}}}}")

    def render(self, template: str) -> str:
        return TOKEN.sub(lambda m: self.resolve(m.group(1).strip()), template)


# Names that contain digits but are not numbers.
NAMED_TERMS = re.compile(r"\b(F1|ResNet-18|SO-100)\b")


def prose_digits(template: str) -> list[str]:
    """Lines of the template that contain a digit outside placeholders, code and names."""
    text = re.sub(r"```.*?```", "", template, flags=re.S)
    bad = []
    for line in text.splitlines():
        stripped = NAMED_TERMS.sub("", TOKEN.sub("", re.sub(r"`[^`]*`", "", line)))
        stripped = re.sub(r"\]\([^)]*\)", "]", stripped)  # link targets
        if re.search(r"\d", stripped):
            bad.append(line)
    return bad


def render_readme(cfg: Config, reports: dict[str, Path]) -> Path:
    template_path = cfg.root / "docs" / "README.template.md"
    template = template_path.read_text(encoding="utf-8")
    bad = prose_digits(template)
    if bad:
        raise ValueError("README template has hard-coded numbers:\n" + "\n".join(bad))
    out = Renderer(cfg, reports, cfg.root / "docs").render(template)
    path = cfg.root / "README.md"
    path.write_text(out, encoding="utf-8")
    return path
