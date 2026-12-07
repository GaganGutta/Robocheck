"""Choose the episodes to hand-label, weighted by check score, and track inclusion probabilities.

Episodes are put in three strata using the tuned flags of a finished run:
  flagged     at least one check flags the episode
  borderline  no flag, but some check's score is in the top `borderline_quantile` of real
              episodes for that check
  clean       everything else
Each (split, stratum) cell is sampled without replacement. The inclusion probability of a
sampled episode is n_cell / N_cell, and 1 / probability is its weight when estimating
dataset-level precision and recall from the labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LABEL_COLUMNS = ["uid", "clean", "issues", "notes", "labeler", "labeled_at"]
STRATA = ("flagged", "borderline", "clean")


def assign_strata(results: pd.DataFrame, borderline_quantile: float) -> pd.Series:
    real = results[(results["kind"] == "real") & results["applicable"]].copy()
    # strictly above the check's quantile, so a score shared by many episodes (ties) does not
    # make all of them borderline
    cut = real.groupby("check")["score"].transform(lambda s: s.quantile(borderline_quantile))
    real["near"] = (real["score"] > cut) & (real["score"] > 0)
    per_ep = real.groupby("uid").agg(flag=("flag", "any"), near=("near", "any"))
    strata = np.where(per_ep["flag"], "flagged", np.where(per_ep["near"], "borderline", "clean"))
    return pd.Series(strata, index=per_ep.index, name="stratum")


def _allocate(n: int, shares: dict[str, float]) -> dict[str, int]:
    """Split n by shares with the largest-remainder rule, so the parts sum to n."""
    total = sum(shares.values()) or 1.0
    exact = {k: n * v / total for k, v in shares.items()}
    out = {k: int(np.floor(v)) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def draw_sample(
    results: pd.DataFrame, table: pd.DataFrame, cfg: dict[str, Any], seed: int
) -> pd.DataFrame:
    n_total = int(cfg.get("n_episodes", 100))
    n_overlap = int(cfg.get("n_overlap", 30))
    shares = cfg.get("stratum_shares", {"flagged": 0.4, "borderline": 0.3, "clean": 0.3})
    strata = assign_strata(results, float(cfg.get("borderline_quantile", 0.9)))
    t = table.set_index("uid")[["split", "task", "duration_s"]].join(strata)
    rng = np.random.default_rng(seed)
    picks = []
    for split in ("tune", "heldout"):
        sub = t[t["split"] == split]
        n_split = n_total // 2 + (n_total % 2 if split == "heldout" else 0)
        avail = {s: int((sub["stratum"] == s).sum()) for s in STRATA}
        want = _allocate(n_split, {s: float(shares.get(s, 0)) for s in STRATA})
        # cells that are too small hand their shortfall to the others, in stratum order
        take = {s: min(want[s], avail[s]) for s in STRATA}
        short = n_split - sum(take.values())
        for s in STRATA:
            extra = min(short, avail[s] - take[s])
            take[s] += extra
            short -= extra
        for s in STRATA:
            cell = sub[sub["stratum"] == s]
            if take[s] == 0:
                continue
            chosen = cell.iloc[rng.permutation(len(cell))[: take[s]]].copy()
            chosen["pi"] = take[s] / len(cell)
            picks.append(chosen)
    sample = pd.concat(picks).reset_index()
    sample["weight"] = 1.0 / sample["pi"]
    # second-labeler overlap: proportional to strata, drawn from the whole sample
    sample["overlap"] = False
    sizes = sample.groupby("stratum").size().to_dict()
    alloc = _allocate(min(n_overlap, len(sample)), {k: float(v) for k, v in sizes.items()})
    for stratum, k in alloc.items():
        members = sample.index[sample["stratum"] == stratum].to_numpy()
        sample.loc[rng.permutation(members)[:k], "overlap"] = True
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(len(sample)))
    return sample


def write_sample(sample: pd.DataFrame, label_dir: Path) -> None:
    label_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(label_dir / "sample.csv", index=False)
    for name in ("labeler_a.csv", "labeler_b.csv"):
        path = label_dir / name
        if not path.exists():
            pd.DataFrame(columns=LABEL_COLUMNS).to_csv(path, index=False)


def read_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LABEL_COLUMNS)
    df = pd.read_csv(path, dtype={"uid": str, "issues": str, "notes": str})
    df["issues"] = df["issues"].fillna("")
    if len(df):
        df["clean"] = df["clean"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df
