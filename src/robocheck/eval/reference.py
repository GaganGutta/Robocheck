"""Evaluate checks against reference labels that come from outside the hand-labeling tool.

`labels/<dataset>/reference.csv` has one row per (episode, issue):
    uid, issue, positive, source, evidence
`issue` is a check name. Only rows with `verified` evidence should be committed: for DROID the
file is produced by scripts/verify_droid_outcomes.py, which records where each outcome came
from and what the frames show.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from robocheck.eval.stats import prf_with_ci


def read_reference(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["uid", "issue", "positive", "source", "evidence"])
    df = pd.read_csv(path, dtype={"uid": str, "issue": str})
    df["positive"] = df["positive"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def evaluate_reference(
    results: pd.DataFrame, ref: pd.DataFrame, n_boot: int, seed: int
) -> dict[str, Any]:
    if ref.empty:
        return {"status": "no reference labels"}
    real = results[(results["kind"] == "real") & results["applicable"]]
    out: dict[str, Any] = {"status": "ok", "per_issue": {}}
    for issue, grp in ref.groupby("issue"):
        r = real[real["check"] == issue].set_index("uid")
        g = grp[grp["uid"].isin(r.index)]
        if g.empty:
            continue
        y = g["positive"].to_numpy(bool)
        yhat = r.loc[g["uid"], "flag"].to_numpy(bool)
        m = prf_with_ci(y, yhat, n_resamples=n_boot, seed=seed)
        out["per_issue"][issue] = {
            "n": int(len(g)),
            "n_positive": int(y.sum()),
            "n_flagged": int(yhat.sum()),
            "sources": sorted(g["source"].dropna().unique().tolist()),
            **{k: v.as_dict() for k, v in m.items()},
        }
    return out
