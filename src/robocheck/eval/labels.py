"""Evaluate checks against the hand labels, and measure agreement between labelers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from robocheck.eval.stats import kappa_with_ci, prf, prf_with_ci


def issue_sets(labels: pd.DataFrame) -> pd.Series:
    return labels.set_index("uid")["issues"].map(
        lambda s: {x.strip() for x in str(s).split(";") if x.strip()}
    )


def evaluate_labels(
    results: pd.DataFrame,
    sample: pd.DataFrame,
    labels_a: pd.DataFrame,
    labels_b: pd.DataFrame,
    checks: list[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if labels_a.empty:
        return {"status": "no labels yet", "n_sampled": int(len(sample))}
    issues = issue_sets(labels_a)
    clean = labels_a.set_index("uid")["clean"]
    s = sample.set_index("uid").loc[lambda d: d.index.isin(labels_a["uid"])]
    real = results[(results["kind"] == "real") & results["uid"].isin(s.index)]
    flags = real.pivot_table(
        index="uid", columns="check", values="flag", aggfunc="any", fill_value=False
    ).astype(bool)
    out: dict[str, Any] = {
        "status": "ok",
        "n_labeled": int(len(s)),
        "n_labeled_heldout": int((s["split"] == "heldout").sum()),
        "n_labeled_issue": int((~clean.loc[s.index]).sum()),
        "per_check": {},
    }
    held = s[s["split"] == "heldout"]
    for check in [*checks, "any"]:
        if check == "any":
            y = ~clean.loc[held.index].to_numpy(bool)
            yhat = flags.reindex(held.index).fillna(False).any(axis=1).to_numpy(bool)
        else:
            if check not in flags:
                continue
            y = np.array([check in issues.get(u, set()) for u in held.index])
            yhat = flags.reindex(held.index)[check].fillna(False).to_numpy(bool)
        w = held["weight"].to_numpy(float)
        strata = held["stratum"].to_numpy()
        raw = prf(y, yhat)
        ipw = prf_with_ci(y, yhat, weights=w, strata=strata, n_resamples=n_boot, seed=seed)
        out["per_check"][check] = {
            "n_positive_labels": int(y.sum()),
            "n_flagged": int(yhat.sum()),
            "raw": {k: raw[k] for k in ("precision", "recall", "f1")},
            "ipw": {k: v.as_dict() for k, v in ipw.items()},
        }

    if not labels_b.empty:
        both = labels_a.merge(labels_b, on="uid", suffixes=("_a", "_b"))
        if len(both):
            k = kappa_with_ci(
                both["clean_a"].to_numpy(),
                both["clean_b"].to_numpy(),
                n_resamples=n_boot,
                seed=seed,
            )
            out["kappa_clean_vs_issue"] = k.as_dict()
            ia, ib = issue_sets(labels_a), issue_sets(labels_b)
            per_type = {}
            for check in checks:
                a = np.array([check in ia.get(u, set()) for u in both["uid"]])
                b = np.array([check in ib.get(u, set()) for u in both["uid"]])
                if a.any() or b.any():
                    per_type[check] = kappa_with_ci(a, b, n_resamples=n_boot, seed=seed).as_dict()
            out["kappa_by_issue"] = per_type
            out["n_overlap_labeled"] = int(len(both))
    return out
