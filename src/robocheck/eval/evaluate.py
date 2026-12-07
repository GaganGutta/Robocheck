"""Turn the long results table into every number the report shows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from robocheck.eval.stats import Interval, mean_with_ci, prf_with_ci
from robocheck.faults.inject import FAULTS, STRENGTHS


def _iv(d: dict[str, Interval]) -> dict[str, dict[str, float]]:
    return {k: v.as_dict() for k, v in d.items()}


def synthetic_pairs(
    results: pd.DataFrame, check: str, faults: list[str] | None = None, strength: str | None = None
) -> pd.DataFrame:
    """Held-out rows for one check: injected copies targeting it plus their clean originals.

    Columns: base_uid, y (fault present), yhat (flagged), score, plus slice columns.
    """
    r = results[(results["check"] == check) & (results["split"] == "heldout")]
    syn = r[(r["kind"] == "synthetic") & (r["target"] == check)]
    if faults is not None:
        syn = syn[syn["fault"].isin(faults)]
    if strength is not None:
        syn = syn[syn["strength"] == strength]
    neg = r[(r["kind"] == "real") & r["base_uid"].isin(syn["base_uid"].unique())]
    out = pd.concat([syn.assign(y=True), neg.assign(y=False)], ignore_index=True)
    out["yhat"] = out["flag"].astype(bool)
    return out


def synthetic_metrics(results: pd.DataFrame, checks: list[str], n_boot: int, seed: int) -> dict:
    out: dict[str, Any] = {}
    for check in checks:
        faults = [f for f, spec in FAULTS.items() if spec.target == check]
        entry: dict[str, Any] = {"faults": faults, "pooled": {}, "by_fault": {}}
        for strength in (*STRENGTHS, None):
            pairs = synthetic_pairs(results, check, strength=strength)
            if not pairs["y"].any():
                continue
            m = prf_with_ci(
                pairs["y"], pairs["yhat"], groups=pairs["base_uid"], n_resamples=n_boot, seed=seed
            )
            entry["pooled"][strength or "all"] = _iv(m) | {
                "n_injected": int(pairs["y"].sum()),
                "n_clean": int((~pairs["y"]).sum()),
            }
        for fault in faults:
            entry["by_fault"][fault] = {}
            for strength in STRENGTHS:
                pairs = synthetic_pairs(results, check, [fault], strength)
                if not pairs["y"].any():
                    continue
                m = prf_with_ci(
                    pairs["y"],
                    pairs["yhat"],
                    groups=pairs["base_uid"],
                    n_resamples=n_boot,
                    seed=seed,
                )
                entry["by_fault"][fault][strength] = _iv(m) | {"n_injected": int(pairs["y"].sum())}
        out[check] = entry
    return out


def pr_curves(results: pd.DataFrame, checks: list[str]) -> dict[str, dict[str, dict]]:
    """Precision and recall over every threshold, per check and strength (held-out)."""
    out: dict[str, dict[str, dict]] = {}
    for check in checks:
        out[check] = {}
        for strength in STRENGTHS:
            pairs = synthetic_pairs(results, check, strength=strength)
            if not pairs["y"].any():
                continue
            s = pairs["score"].to_numpy()
            y = pairs["y"].to_numpy()
            ts = np.unique(np.concatenate([[-np.inf], s]))
            prec, rec = [], []
            for t in ts:
                yhat = s > t
                tp = int((y & yhat).sum())
                fp = int((~y & yhat).sum())
                if tp + fp == 0:
                    continue
                prec.append(tp / (tp + fp))
                rec.append(tp / y.sum())
            out[check][strength] = {"precision": prec, "recall": rec}
    return out


def detection_by_any(results: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Share of injected episodes flagged by at least one check, and which checks fire."""
    syn = results[(results["kind"] == "synthetic") & (results["split"] == "heldout")]
    out: dict[str, Any] = {}
    for fault in FAULTS:
        out[fault] = {}
        for strength in STRENGTHS:
            s = syn[(syn["fault"] == fault) & (syn["strength"] == strength)]
            if s.empty:
                continue
            per_ep = s.groupby("uid")["flag"].any()
            iv = mean_with_ci(per_ep.to_numpy(float), n_resamples=n_boot, seed=seed)
            rates = s.groupby("check")["flag"].mean().round(3).to_dict()
            out[fault][strength] = {"any_check": iv.as_dict(), "by_check": rates}
    return out


def real_flag_rates(results: pd.DataFrame, checks: list[str], n_boot: int, seed: int) -> dict:
    real = results[results["kind"] == "real"]
    out = {}
    for check in checks:
        r = real[(real["check"] == check) & real["applicable"]]
        held = r[r["split"] == "heldout"]
        out[check] = {
            "n_applicable": int(len(r)),
            "flag_rate_all": mean_with_ci(
                r["flag"].to_numpy(float), n_resamples=n_boot, seed=seed
            ).as_dict(),
            "flag_rate_heldout": mean_with_ci(
                held["flag"].to_numpy(float), n_resamples=n_boot, seed=seed
            ).as_dict(),
        }
    return out


def slice_table(
    results: pd.DataFrame, checks: list[str], n_boot: int, seed: int, min_n: int
) -> pd.DataFrame:
    """Recall on injected faults and false positive rate on clean episodes, per slice."""
    rows = []
    for check in checks:
        for strength in STRENGTHS:
            pairs = synthetic_pairs(results, check, strength=strength)
            if not pairs["y"].any():
                continue
            pos, neg = pairs[pairs["y"]], pairs[~pairs["y"]]
            overall_rec = float(pos["yhat"].mean())
            overall_fpr = float(neg["yhat"].mean()) if len(neg) else float("nan")
            for kind in ("fault_camera", "task", "length_bin"):
                for value, grp in pos.groupby(kind, dropna=True):
                    if len(grp) < min_n:
                        continue
                    iv = mean_with_ci(grp["yhat"].to_numpy(float), n_resamples=n_boot, seed=seed)
                    rows.append(
                        {
                            "check": check,
                            "strength": strength,
                            "metric": "recall",
                            "slice_kind": kind,
                            "slice": value,
                            "n": len(grp),
                            "value": iv.value,
                            "low": iv.low,
                            "high": iv.high,
                            "overall": overall_rec,
                        }
                    )
                if kind == "fault_camera":
                    continue
                for value, grp in neg.groupby(kind, dropna=True):
                    if len(grp) < min_n:
                        continue
                    iv = mean_with_ci(grp["yhat"].to_numpy(float), n_resamples=n_boot, seed=seed)
                    rows.append(
                        {
                            "check": check,
                            "strength": strength,
                            "metric": "fpr",
                            "slice_kind": kind,
                            "slice": value,
                            "n": len(grp),
                            "value": iv.value,
                            "low": iv.low,
                            "high": iv.high,
                            "overall": overall_fpr,
                        }
                    )
    return pd.DataFrame(rows)


def callouts(slices: pd.DataFrame, min_overall_recall: float, gap: float) -> list[dict]:
    """Slices where a check that looks fine overall does much worse."""
    if slices.empty:
        return []
    out = []
    rec = slices[slices["metric"] == "recall"]
    bad = rec[
        (rec["overall"] >= min_overall_recall)
        & (rec["value"] <= rec["overall"] - gap)
        & (rec["high"] < rec["overall"])
    ]
    for r in bad.itertuples():
        out.append(
            {
                "check": r.check,
                "strength": r.strength,
                "metric": "recall",
                "slice_kind": r.slice_kind,
                "slice": r.slice,
                "n": r.n,
                "value": r.value,
                "low": r.low,
                "high": r.high,
                "overall": r.overall,
            }
        )
    fpr = slices[slices["metric"] == "fpr"]
    bad = fpr[(fpr["value"] >= fpr["overall"] + gap / 2) & (fpr["low"] > fpr["overall"])]
    for r in bad.itertuples():
        out.append(
            {
                "check": r.check,
                "strength": r.strength,
                "metric": "fpr",
                "slice_kind": r.slice_kind,
                "slice": r.slice,
                "n": r.n,
                "value": r.value,
                "low": r.low,
                "high": r.high,
                "overall": r.overall,
            }
        )
    # one row per (check, metric, slice): keep the strength with the largest gap
    if not out:
        return out
    df = pd.DataFrame(out)
    df["gap"] = (df["overall"] - df["value"]).abs()
    df = df.sort_values("gap", ascending=False).drop_duplicates(
        ["check", "metric", "slice_kind", "slice"]
    )
    return df.drop(columns="gap").to_dict("records")


def ship_summary(results: pd.DataFrame, table: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """If this dataset were a delivery: what share is rejected, why, and the hours it costs."""
    real = results[(results["kind"] == "real") & results["applicable"]]
    flags = real.pivot_table(
        index="uid", columns="check", values="flag", aggfunc="any", fill_value=False
    ).astype(bool)
    t = table.set_index("uid").loc[flags.index]
    rejected = flags.any(axis=1)
    hours = t["duration_s"] / 3600.0
    held = (t["split"] == "heldout").to_numpy()
    by_check = {}
    for check in flags.columns:
        f = flags[check]
        only = f & (flags.sum(axis=1) == 1)
        by_check[check] = {
            "episodes": int(f.sum()),
            "only_reason": int(only.sum()),
            "hours": float(hours[f].sum()),
        }
    return {
        "episodes": int(len(flags)),
        "hours_total": float(hours.sum()),
        "rejected_episodes": int(rejected.sum()),
        "hours_rejected": float(hours[rejected].sum()),
        "reject_rate_all": mean_with_ci(
            rejected.to_numpy(float), n_resamples=n_boot, seed=seed
        ).as_dict(),
        "reject_rate_heldout": mean_with_ci(
            rejected.to_numpy(float)[held], n_resamples=n_boot, seed=seed
        ).as_dict(),
        "hours_rejected_share_heldout": float(hours[rejected & held].sum() / hours[held].sum())
        if held.any()
        else float("nan"),
        "by_check": by_check,
        # what the per-check rates would add up to if no episode were flagged twice
        "sum_of_check_rates": float(flags.sum(axis=0).sum() / max(len(flags), 1)),
        "rejected_uids": sorted(flags.index[rejected].tolist()),
    }
