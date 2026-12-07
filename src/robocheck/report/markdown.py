"""Markdown tables generated from results.json. The README uses the same functions."""

from __future__ import annotations

from typing import Any

from robocheck.faults.inject import STRENGTHS


def iv(d: dict[str, float] | None, digits: int = 2, pct: bool = False) -> str:
    if not d:
        return "n/a"
    v, lo, hi = d.get("value"), d.get("low"), d.get("high")
    if v is None or v != v:  # NaN
        return "n/a"
    scale, suffix = (100.0, "%") if pct else (1.0, "")
    d_ = 0 if pct and digits == 2 else digits
    if lo is None or lo != lo or hi is None or hi != hi:
        return f"{v * scale:.{d_}f}{suffix}"
    return f"{v * scale:.{d_}f}{suffix} [{lo * scale:.{d_}f}, {hi * scale:.{d_}f}]"


def synthetic_table(res: dict[str, Any]) -> str:
    syn = res.get("synthetic", {})
    if not syn:
        return "_No injected faults for this dataset._\n"
    head = (
        "| Check | Faults | "
        + " | ".join(f"{s} recall" for s in STRENGTHS)
        + " | Precision (all) | F1 (all) | Clean FPR |\n"
    )
    head += "|---|---|" + "---|" * (len(STRENGTHS) + 3) + "\n"
    lines = []
    for check, e in syn.items():
        pooled = e.get("pooled", {})
        cells = [iv(pooled.get(s, {}).get("recall")) for s in STRENGTHS]
        allp = pooled.get("all", {})
        lines.append(
            f"| {check} | {', '.join(e['faults'])} | "
            + " | ".join(cells)
            + f" | {iv(allp.get('precision'))} | {iv(allp.get('f1'))} | {iv(allp.get('fpr'))} |"
        )
    return head + "\n".join(lines) + "\n"


def by_fault_table(res: dict[str, Any]) -> str:
    syn = res.get("synthetic", {})
    rows = []
    for check, e in syn.items():
        for fault, by_s in e.get("by_fault", {}).items():
            det = res.get("detected_by_any", {}).get(fault, {})
            cells = []
            for s in STRENGTHS:
                m = by_s.get(s)
                if not m:
                    cells.append("n/a")
                    continue
                any_ = det.get(s, {}).get("any_check")
                cells.append(f"{iv(m['recall'])} / any: {iv(any_)}")
            rows.append(f"| {fault} | {check} | " + " | ".join(cells) + " |")
    if not rows:
        return ""
    head = "| Fault | Target check | " + " | ".join(STRENGTHS) + " |\n|---|---|" + "---|" * 3
    return head + "\n" + "\n".join(rows) + "\n"


def thresholds_table(res: dict[str, Any]) -> str:
    rows = ["| Check | Default | Tuned | Rule | Tune-split flag rate |", "|---|---|---|---|---|"]
    for check, t in res.get("thresholds", {}).items():
        rate = t.get("tune_flag_rate")
        rate_s = f"{rate:.3f}" if isinstance(rate, float) else "n/a"
        rows.append(f"| {check} | {t['default']:.4g} | {t['tuned']:.4g} | {t['rule']} | {rate_s} |")
    return "\n".join(rows) + "\n"


def real_table(res: dict[str, Any]) -> str:
    rows = [
        "| Check | Episodes checked | Flag rate, all | Flag rate, held-out |",
        "|---|---|---|---|",
    ]
    for check, r in res.get("real", {}).items():
        rows.append(
            f"| {check} | {r['n_applicable']} | {iv(r['flag_rate_all'], pct=True)} | "
            f"{iv(r['flag_rate_heldout'], pct=True)} |"
        )
    return "\n".join(rows) + "\n"


def callout_table(res: dict[str, Any]) -> str:
    rows = res.get("slices", {}).get("callouts", [])
    if not rows:
        return "_No slice met the call-out rule._\n"
    out = [
        "| Check | Strength | Metric | Slice | n | Slice value [95% CI] | All episodes |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['check']} | {r['strength']} | {r['metric']} | {r['slice_kind']} = "
            f"{r['slice']} | {r['n']} | {r['value']:.2f} [{r['low']:.2f}, {r['high']:.2f}] | "
            f"{r['overall']:.2f} |"
        )
    return "\n".join(out) + "\n"


def ship_table(res: dict[str, Any]) -> str:
    s = res.get("ship")
    if not s:
        return ""
    share = s["hours_rejected"] / max(s["hours_total"], 1e-9) * 100
    head = (
        f"- Episodes: {s['episodes']} ({s['hours_total']:.2f} h of robot time)\n"
        f"- Combined reject rate, all checks (an episode counts once): "
        f"{iv(s['reject_rate_all'], pct=True)}, {s['rejected_episodes']} episodes, "
        f"{s['hours_rejected']:.2f} h ({share:.1f}% of hours)\n"
        f"- Same, held-out split only: {iv(s['reject_rate_heldout'], pct=True)}\n"
        f"- Per-check flag rates added up: {s['sum_of_check_rates'] * 100:.1f}% "
        f"(the gap to the combined rate is episodes flagged by more than one check)\n\n"
    )
    rows = ["| Check | Episodes flagged | Only reason | Hours flagged |", "|---|---|---|---|"]
    for check, b in sorted(s["by_check"].items(), key=lambda kv: -kv[1]["episodes"]):
        rows.append(f"| {check} | {b['episodes']} | {b['only_reason']} | {b['hours']:.3f} |")
    return head + "\n".join(rows) + "\n"


def labeled_table(res: dict[str, Any]) -> str:
    lab = res.get("labeled", {})
    if lab.get("status") != "ok":
        return (
            f"_No hand labels yet ({lab.get('n_sampled', 0)} episodes sampled). "
            "Run the labeling tool, then `robocheck run` again._\n"
        )
    out = [
        f"Labeled episodes: {lab['n_labeled']} ({lab['n_labeled_heldout']} held-out, "
        f"{lab['n_labeled_issue']} with an issue). Metrics use held-out labels only.\n",
        "| Check | Labeled positives | Flagged | Raw P / R | IPW precision | IPW recall | IPW F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for check, m in lab["per_check"].items():
        raw = m["raw"]
        rp = "n/a" if raw["precision"] != raw["precision"] else f"{raw['precision']:.2f}"
        rr = "n/a" if raw["recall"] != raw["recall"] else f"{raw['recall']:.2f}"
        out.append(
            f"| {check} | {m['n_positive_labels']} | {m['n_flagged']} | {rp} / {rr} | "
            f"{iv(m['ipw']['precision'])} | {iv(m['ipw']['recall'])} | {iv(m['ipw']['f1'])} |"
        )
    if "kappa_clean_vs_issue" in lab:
        out.append(
            f"\nCohen's kappa, clean vs issue, {lab['n_overlap_labeled']} overlap episodes: "
            f"{iv(lab['kappa_clean_vs_issue'])}"
        )
    return "\n".join(out) + "\n"


def reference_table(res: dict[str, Any]) -> str:
    ref = res.get("reference", {})
    if ref.get("status") != "ok":
        return "_No reference labels for this dataset._\n"
    out = [
        "| Check | Episodes | Positives | Flagged | Precision | Recall | F1 | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for issue, m in ref["per_issue"].items():
        out.append(
            f"| {issue} | {m['n']} | {m['n_positive']} | {m['n_flagged']} | "
            f"{iv(m['precision'])} | {iv(m['recall'])} | {iv(m['f1'])} | "
            f"{'; '.join(m['sources'])} |"
        )
    return "\n".join(out) + "\n"
