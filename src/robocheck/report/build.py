"""Write a report folder: results.json, tables, figures, injection log."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from robocheck.checks import Check
from robocheck.config import Config, DatasetSpec
from robocheck.data.download import local_root, read_revisions
from robocheck.data.episode import Episode, load_episode
from robocheck.eval import evaluate as ev
from robocheck.eval.labels import evaluate_labels
from robocheck.eval.reference import evaluate_reference, read_reference
from robocheck.eval.stats import set_ci_level
from robocheck.faults.inject import STRENGTHS, inject
from robocheck.labeling.sample import read_labels
from robocheck.pipeline import prepare
from robocheck.report import figures, markdown


def _git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def operating_points(results: dict[str, Any]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for check, e in results.get("synthetic", {}).items():
        out[check] = {}
        for s in STRENGTHS:
            m = e.get("pooled", {}).get(s)
            if m:
                out[check][s] = {
                    "precision": m["precision"]["value"],
                    "recall": m["recall"]["value"],
                }
    return out


def evaluate_all(out: dict[str, Any], cfg: Config, spec: DatasetSpec) -> dict[str, Any]:
    ecfg = cfg.section("eval", spec)
    n_boot = int(ecfg.get("bootstrap_resamples", 2000))
    seed = int(ecfg.get("seed", 0))
    set_ci_level(float(ecfg.get("ci_level", 0.95)))
    results: pd.DataFrame = out["results"]
    table: pd.DataFrame = out["table"]
    checks: list[str] = out["checks"]
    has_syn = bool((results["kind"] == "synthetic").any())
    res: dict[str, Any] = {
        "dataset": spec.name,
        "description": spec.description,
        "repos": list(spec.repos),
        "revisions": {r: read_revisions(cfg.data_root).get(r, "unknown") for r in spec.repos},
        "disabled_checks": list(spec.disabled_checks),
        "n_episodes": int(len(table)),
        "n_tune": int((table["split"] == "tune").sum()),
        "n_heldout": int((table["split"] == "heldout").sum()),
        "hours_total": float(table["duration_s"].sum() / 3600),
        "tasks": table.groupby("task").size().to_dict(),
        "thresholds": out["thresholds"],
        "bootstrap_resamples": n_boot,
        "ci_level": float(ecfg.get("ci_level", 0.95)),
    }
    if has_syn:
        res["synthetic"] = ev.synthetic_metrics(results, checks, n_boot, seed)
        res["detected_by_any"] = ev.detection_by_any(results, n_boot, seed)
        min_n = int(ecfg.get("slice_min_n", 8))
        slices = ev.slice_table(results, checks, n_boot, seed, min_n)
        res["slices"] = {
            "callouts": ev.callouts(
                slices,
                float(ecfg.get("callout_min_overall_recall", 0.7)),
                float(ecfg.get("callout_gap", 0.25)),
            ),
        }
        out["slices_df"] = slices
    res["real"] = ev.real_flag_rates(results, checks, n_boot, seed)
    res["ship"] = ev.ship_summary(results, table, n_boot, seed)

    label_dir = cfg.root / "labels" / spec.name
    res["reference"] = evaluate_reference(
        results, read_reference(label_dir / "reference.csv"), n_boot, seed
    )
    sample_path = label_dir / "sample.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        res["labeled"] = evaluate_labels(
            results,
            sample,
            read_labels(label_dir / "labeler_a.csv"),
            read_labels(label_dir / "labeler_b.csv"),
            checks,
            n_boot,
            seed,
        )
    else:
        res["labeled"] = {"status": "no sample drawn yet", "n_sampled": 0}
    return res


def _preview(cfg: Config, ep: Episode, cam: str, k: int) -> tuple[np.ndarray, np.ndarray] | None:
    from robocheck.data.preview import decode_preview

    rel = ep.meta.get("video_files", {}).get(cam)
    seg = ep.meta.get("video_segments", {}).get(cam)
    if not rel or not seg:
        return None
    path = local_root(cfg.data_root, ep.repo_id) / rel
    if not path.exists():
        return None
    try:
        frames, idx = decode_preview(path, seg[0], seg[1], ep.fps, width=240, step=1)
    except Exception:
        return None
    return (frames, idx) if len(frames) else None


def strip_for(cfg: Config, check: Check, ep: Episode, path: Path, title: str, k: int = 8) -> None:
    r = check.run(ep)
    cams = [c for c in r.frame_flags if c in ep.frames]
    if cams:
        cam = max(cams, key=lambda c: int(r.frame_flags[c].sum()))
        native_flags = r.frame_index[cam][r.frame_flags[cam]]
    else:
        static = [c for c in ep.frames if "wrist" not in c] or list(ep.frames)
        cam = static[0]
        native_flags = (
            r.frame_index["robot"][r.frame_flags["robot"]]
            if "robot" in r.frame_flags
            else np.zeros(0, int)
        )
    fr = ep.frames[cam]
    if native_flags.size:
        lo = max(int(native_flags.min()) - int(ep.fps), 0)
        hi = min(int(native_flags.max()) + int(ep.fps), ep.length - 1)
    else:
        lo, hi = 0, ep.length - 1
    targets = np.unique(np.linspace(lo, hi, k).round().astype(int))
    prev = None if ep.meta.get("injected") else _preview(cfg, ep, cam, k)
    if prev is not None:
        frames_all, idx_all = prev
    else:
        frames_all, idx_all = fr.gray, fr.frame_idx
    pos = np.clip(np.searchsorted(idx_all, targets), 0, len(idx_all) - 1)
    frames, idx = frames_all[pos], idx_all[pos]
    flagged_set = set(native_flags.tolist())
    step = int(np.median(np.diff(fr.frame_idx))) if len(fr.frame_idx) > 1 else 1
    flagged = (
        np.array([any(abs(i - f) < step for f in flagged_set) for i in idx])
        if flagged_set
        else np.zeros(len(idx), bool)
    )

    t = np.arange(ep.length) / ep.fps
    if check.name == "sensor" and r.details.get("worst_channel"):
        kind, name = r.details["worst_channel"].split(".", 1)
        j = list(ep.state_names).index(name)
        sig = (ep.states if kind == "state" else ep.effort)[:, [j]]
        names = [r.details["worst_channel"]]
        if kind == "state" and name in ep.action_names:
            sig = np.column_stack([sig[:, 0], ep.actions[:, list(ep.action_names).index(name)]])
            names.append(f"action.{name}")
    else:
        x = ep.states.astype(float)
        sd = np.nanstd(x, axis=0)
        sig = (x - np.nanmean(x, axis=0)) / np.where(sd > 0, sd, 1)
        sig = sig[:, : min(6, sig.shape[1])]
        names = [f"state.{n}" for n in ep.state_names[: sig.shape[1]]]
    spans = []
    if native_flags.size:
        for s in np.split(
            np.sort(native_flags), np.flatnonzero(np.diff(np.sort(native_flags)) > step) + 1
        ):
            spans.append((s[0] / ep.fps, (s[-1] + step) / ep.fps))
    # the details that explain the flag first: non-zero values before zeros
    items = sorted(
        r.details.items(),
        key=lambda kv: kv[1] is None or (isinstance(kv[1], (int, float, str)) and not kv[1]),
    )
    details = ", ".join(f"{k_}={v}" for k_, v in items[:6])
    figures.failure_strip(
        frames,
        idx,
        flagged,
        t[: len(sig)],
        sig,
        names,
        spans,
        path,
        title,
        f"camera {cam}; score {r.score:.3g} (threshold {check.threshold:.3g}); {details}",
    )


def failure_strips(
    cfg: Config, out: dict[str, Any], checks: list[Check], fig_dir: Path, n_max: int = 5
) -> list[dict[str, Any]]:
    """Pick up to n_max flagged real episodes, one per check, highest score relative to its
    threshold. If fewer than 3 real examples exist, add severe injected ones."""
    results: pd.DataFrame = out["results"]
    table = out["table"].set_index("uid")
    by_name = {c.name: c for c in checks}
    real = results[(results["kind"] == "real") & results["flag"]].copy()
    real["margin"] = real["score"] / real["threshold"].where(real["threshold"] > 0, 1e-9)
    picks, used = [], set()
    for row in real.sort_values("margin", ascending=False).itertuples():
        if row.check in {p["check"] for p in picks} or row.uid in used:
            continue
        picks.append({"check": row.check, "uid": row.uid, "kind": "real"})
        used.add(row.uid)
        if len(picks) >= n_max:
            break
    if len(picks) < 3:
        syn = results[
            (results["kind"] == "synthetic")
            & (results["strength"] == "severe")
            & (results["check"] == results["target"])
            & results["flag"]
        ]
        for row in syn.sort_values("score", ascending=False).itertuples():
            if row.check in {p["check"] for p in picks}:
                continue
            picks.append(
                {"check": row.check, "uid": row.base_uid, "kind": "synthetic", "fault": row.fault}
            )
            if len(picks) >= 3:
                break
    made = []
    fcfg = cfg.section("faults")
    for i, p in enumerate(picks):
        ep = prepare(load_episode(Path(table.loc[p["uid"], "dir"])), out.get("prep"))
        label = "real episode"
        if p["kind"] == "synthetic":
            ep, _ = inject(ep, p["fault"], "severe", fcfg[p["fault"]]["severe"], int(fcfg["seed"]))
            label = f"injected {p['fault']} (severe)"
        path = fig_dir / f"strip_{i + 1}_{p['check']}.png"
        strip_for(cfg, by_name[p["check"]], ep, path, f"{p['check']}: {ep.uid} ({label})")
        made.append({**p, "path": path.name, "task": str(table.loc[p["uid"], "task"])})
    return made


def write_report(
    out: dict[str, Any],
    res: dict[str, Any],
    cfg: Config,
    spec: DatasetSpec,
    checks: list[Check],
    report_dir: Path,
    timings: dict[str, float],
) -> None:
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: pd.DataFrame = out["results"]
    results.drop(columns=["dir"], errors="ignore").to_csv(
        report_dir / "results_long.csv.gz", index=False
    )
    real = results[results["kind"] == "real"]
    wide = real.pivot_table(index="uid", columns="check", values=["score", "flag"], aggfunc="first")
    wide.columns = [f"{c}_{v}" for v, c in wide.columns]
    out["table"].set_index("uid").drop(columns=["dir"]).join(wide).to_csv(
        report_dir / "episodes.csv"
    )
    with (report_dir / "injections.jsonl").open("w", encoding="utf-8") as f:
        for rec in out["injections"]:
            f.write(json.dumps(rec, default=str) + "\n")
    (report_dir / "fitted_state.json").write_text(
        json.dumps(out["fitted"], indent=1, default=float), encoding="utf-8"
    )
    if "slices_df" in out:
        out["slices_df"].to_csv(report_dir / "slices.csv", index=False)

    if "synthetic" in res:
        curves = ev.pr_curves(results, out["checks"])
        (report_dir / "pr_curves.json").write_text(json.dumps(curves), encoding="utf-8")
        ecfg = cfg.section("eval", spec)
        budget = float(ecfg["target_fpr"]) if ecfg.get("threshold_rule") == "clean_fpr" else None
        figures.pr_curves(
            curves,
            operating_points(res),
            fig_dir / "pr_curves.png",
            f"{spec.name}: precision vs recall on injected faults",
            res["thresholds"],
            budget,
        )
        callouts = res.get("slices", {}).get("callouts", [])
        figures.slice_dots(
            callouts[:12],
            fig_dir / "slice_callouts.png",
            f"{spec.name}: slices that do much worse than the whole",
        )
    timing_state = out["fitted"].get("timing", {})
    figures.sync_lags(
        timing_state,
        fig_dir / "sync_lags.png",
        f"{spec.name}: camera sync lag estimates on clean tuning episodes",
    )
    res["strips"] = failure_strips(cfg, out, checks, fig_dir)
    timings["report_s"] = time.perf_counter() - t0
    res["timings"] = {k: round(v, 1) for k, v in timings.items()}
    res["run"] = {
        "git_commit": _git_commit(cfg.root),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (report_dir / "results.json").write_text(
        json.dumps(res, indent=1, default=float), encoding="utf-8"
    )
    (report_dir / "summary.md").write_text(summary_markdown(res), encoding="utf-8")


def summary_markdown(res: dict[str, Any]) -> str:
    parts = [
        f"# robocheck report: {res['dataset']}\n",
        f"{res['description']}\n",
        f"{res['n_episodes']} episodes ({res['hours_total']:.2f} h), split {res['n_tune']} tune / "
        f"{res['n_heldout']} held-out. Intervals are 95% bootstrap intervals over "
        f"{res['bootstrap_resamples']} episode-level resamples.\n",
    ]
    if res.get("disabled_checks"):
        parts.append(f"Disabled checks: {', '.join(res['disabled_checks'])}.\n")
    parts += ["## Thresholds\n", markdown.thresholds_table(res)]
    if "synthetic" in res:
        parts += [
            "## Injected faults (held-out)\n",
            markdown.synthetic_table(res),
            "\n### By fault\n",
            markdown.by_fault_table(res),
            "\n## What averages hide\n",
            markdown.callout_table(res),
        ]
    parts += [
        "\n## Real episodes\n",
        markdown.real_table(res),
        "\n## Hand-labeled set\n",
        markdown.labeled_table(res),
        "\n## Reference labels\n",
        markdown.reference_table(res),
        "\n## Ship / no-ship\n",
        markdown.ship_table(res),
    ]
    t = res.get("timings", {})
    parts.append("\n## Runtime (s)\n" + ", ".join(f"{k} {v}" for k, v in t.items()) + "\n")
    return "\n".join(parts)
