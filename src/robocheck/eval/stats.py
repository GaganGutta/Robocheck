"""Precision, recall, F1, Cohen's kappa and episode-level bootstrap confidence intervals.

Every statistic is computed from per-episode arrays. The bootstrap resamples whole episodes
(optionally within strata), never frames, by drawing a (B, n) matrix of resample counts.
Inverse-probability weights from a stratified sample multiply those counts, so weighted and
unweighted estimates share one code path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

CI_LEVEL = 0.95  # set from checks.yaml (eval.ci_level) by the report builder


def set_ci_level(level: float) -> None:
    global CI_LEVEL
    CI_LEVEL = float(level)


def _quantiles(alpha: float | None) -> tuple[float, float]:
    a = (1.0 - CI_LEVEL) if alpha is None else alpha
    return 100 * a / 2, 100 * (1 - a / 2)


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def fmt(self, digits: int = 2) -> str:
        if not np.isfinite(self.value):
            return "n/a"
        if not (np.isfinite(self.low) and np.isfinite(self.high)):
            return f"{self.value:.{digits}f}"
        return f"{self.value:.{digits}f} [{self.low:.{digits}f}, {self.high:.{digits}f}]"


def resample_counts(
    n: int, n_resamples: int, rng: np.random.Generator, strata: np.ndarray | None = None
) -> np.ndarray:
    """(B, n) matrix: how many times each episode appears in each bootstrap resample.

    With strata, each stratum is resampled separately and keeps its size.
    """
    counts = np.zeros((n_resamples, n), np.float64)
    if n == 0:
        return counts
    if strata is None:
        strata = np.zeros(n, int)
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        k = len(members)
        counts[:, members] = rng.multinomial(k, np.full(k, 1.0 / k), size=n_resamples)
    return counts


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def confusion(
    y: np.ndarray, yhat: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted TP, FP, FN, TN. `w` is (n,) or (B, n); results are scalars or (B,)."""
    y = np.asarray(y, bool)
    yhat = np.asarray(yhat, bool)
    tp = (w * (y & yhat)).sum(axis=-1)
    fp = (w * (~y & yhat)).sum(axis=-1)
    fn = (w * (y & ~yhat)).sum(axis=-1)
    tn = (w * (~y & ~yhat)).sum(axis=-1)
    return tp, fp, fn, tn


def prf_from_counts(tp, fp, fn, tn) -> dict[str, np.ndarray]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    fpr = _ratio(fp, fp + tn)
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def prf(y, yhat, weights: np.ndarray | None = None) -> dict[str, float]:
    y = np.asarray(y, bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    tp, fp, fn, tn = confusion(y, yhat, w)
    out = {k: float(v) for k, v in prf_from_counts(tp, fp, fn, tn).items()}
    out.update(tp=float(tp), fp=float(fp), fn=float(fn), tn=float(tn))
    return out


def prf_with_ci(
    y,
    yhat,
    *,
    weights: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float | None = None,
) -> dict[str, Interval]:
    """Precision, recall, F1 and FPR with percentile bootstrap intervals.

    `groups` maps each row to an episode; rows of the same episode (for example a clean episode
    and its injected copy) are resampled together. Without groups each row is one episode.
    """
    y = np.asarray(y, bool)
    yhat = np.asarray(yhat, bool)
    n = len(y)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    if groups is None:
        groups = np.arange(n)
    uniq, inv = np.unique(groups, return_inverse=True)
    g_strata = None
    if strata is not None:
        strata = np.asarray(strata)
        g_strata = np.array([strata[inv == g][0] for g in range(len(uniq))])
    rng = np.random.default_rng(seed)
    gc = resample_counts(len(uniq), n_resamples, rng, g_strata)  # (B, groups)
    wb = gc[:, inv] * w  # (B, rows)
    point = prf_from_counts(*confusion(y, yhat, w))
    boot = prf_from_counts(*confusion(y, yhat, wb))
    q = _quantiles(alpha)
    out = {}
    for k in ("precision", "recall", "f1", "fpr"):
        b = boot[k][np.isfinite(boot[k])]
        lo, hi = np.percentile(b, q) if b.size else (np.nan, np.nan)
        out[k] = Interval(float(point[k]), float(lo), float(hi), int(len(uniq)))
    return out


def cohen_kappa(a, b, weights: np.ndarray | None = None) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    cats = np.unique(np.concatenate([a, b]))
    total = w.sum()
    if total <= 0:
        return float("nan")
    po = w[a == b].sum() / total
    pe = sum((w[a == c].sum() / total) * (w[b == c].sum() / total) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def kappa_with_ci(
    a, b, *, n_resamples: int = 2000, seed: int = 0, alpha: float | None = None
) -> Interval:
    a = np.asarray(a)
    b = np.asarray(b)
    rng = np.random.default_rng(seed)
    counts = resample_counts(len(a), n_resamples, rng)
    vals = np.array([cohen_kappa(a, b, c) for c in counts])
    vals = vals[np.isfinite(vals)]
    q = _quantiles(alpha)
    lo, hi = np.percentile(vals, q) if vals.size else (np.nan, np.nan)
    return Interval(cohen_kappa(a, b), float(lo), float(hi), len(a))


def mean_with_ci(
    x, *, weights: np.ndarray | None = None, n_resamples: int = 2000, seed: int = 0
) -> Interval:
    """Weighted mean of a per-episode quantity (for example a reject indicator)."""
    x = np.asarray(x, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    counts = resample_counts(len(x), n_resamples, np.random.default_rng(seed)) * w
    vals = _ratio((counts * x).sum(axis=1), counts.sum(axis=1))
    lo, hi = np.nanpercentile(vals, _quantiles(None)) if len(x) else (np.nan, np.nan)
    point = float((w * x).sum() / w.sum()) if len(x) else float("nan")
    return Interval(point, float(lo), float(hi), len(x))
