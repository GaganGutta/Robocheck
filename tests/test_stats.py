from __future__ import annotations

import numpy as np
import pytest

from robocheck.eval.stats import (
    cohen_kappa,
    kappa_with_ci,
    mean_with_ci,
    prf,
    prf_with_ci,
    resample_counts,
)


def test_prf_basic():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    yhat = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    m = prf(y, yhat)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 5)


def test_prf_undefined_precision_is_nan():
    m = prf(np.array([1, 0], bool), np.array([0, 0], bool))
    assert np.isnan(m["precision"]) and m["recall"] == 0.0


def test_resample_counts_rows_sum_to_n_and_respect_strata():
    rng = np.random.default_rng(0)
    strata = np.array([0] * 7 + [1] * 3)
    c = resample_counts(10, 500, rng, strata)
    assert c.shape == (500, 10)
    assert np.all(c[:, :7].sum(axis=1) == 7)
    assert np.all(c[:, 7:].sum(axis=1) == 3)


def test_bootstrap_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(1)
    y = rng.random(200) < 0.3
    yhat = np.where(rng.random(200) < 0.85, y, ~y)
    a = prf_with_ci(y, yhat, seed=3, n_resamples=500)
    b = prf_with_ci(y, yhat, seed=3, n_resamples=500)
    assert a == b
    for k in ("precision", "recall", "f1"):
        assert a[k].low <= a[k].value <= a[k].high


def test_bootstrap_resamples_episodes_not_rows():
    """Duplicating every row of an episode must not shrink the interval when rows are grouped
    by episode, but does when each row is (wrongly) treated as independent."""
    rng = np.random.default_rng(2)
    y = rng.random(60) < 0.5
    yhat = np.where(rng.random(60) < 0.8, y, ~y)
    base = prf_with_ci(y, yhat, n_resamples=2000, seed=0)["recall"]
    rep = 20
    y20, yhat20 = np.repeat(y, rep), np.repeat(yhat, rep)
    groups = np.repeat(np.arange(60), rep)
    grouped = prf_with_ci(y20, yhat20, groups=groups, n_resamples=2000, seed=0)["recall"]
    naive = prf_with_ci(y20, yhat20, n_resamples=2000, seed=0)["recall"]
    width = lambda iv: iv.high - iv.low  # noqa: E731
    assert grouped.n == 60 and naive.n == 1200
    assert width(grouped) == pytest.approx(width(base), rel=0.25)
    assert width(naive) < 0.5 * width(grouped)


def test_bootstrap_coverage_is_roughly_nominal():
    """A 95% interval for recall should contain the true recall most of the time."""
    true_recall = 0.7
    covered = 0
    trials = 200
    for t in range(trials):
        rng = np.random.default_rng(100 + t)
        y = np.ones(80, bool)
        yhat = rng.random(80) < true_recall
        iv = prf_with_ci(y, yhat, n_resamples=400, seed=t)["recall"]
        covered += iv.low <= true_recall <= iv.high
    assert 0.88 <= covered / trials <= 0.99


def test_inverse_probability_weights_recover_population_recall():
    """Oversample flagged episodes, then reweight: the estimate is unbiased for the population,
    while the raw estimate on the sample is inflated."""
    rng = np.random.default_rng(5)
    n = 20000
    flagged = rng.random(n) < 0.05
    truth = np.where(flagged, rng.random(n) < 0.4, rng.random(n) < 0.02)
    pop_recall = (truth & flagged).sum() / truth.sum()
    raw_est, ipw_est = [], []
    for rep in range(40):
        r = np.random.default_rng(rep)
        idx_f = r.choice(np.flatnonzero(flagged), 300, replace=False)
        idx_u = r.choice(np.flatnonzero(~flagged), 300, replace=False)
        idx = np.concatenate([idx_f, idx_u])
        w = np.where(flagged[idx], flagged.sum() / 300, (~flagged).sum() / 300)
        raw_est.append(prf(truth[idx], flagged[idx])["recall"])
        ipw_est.append(prf(truth[idx], flagged[idx], w)["recall"])
        if rep == 0:
            iv = prf_with_ci(truth[idx], flagged[idx], weights=w, strata=flagged[idx], seed=0)[
                "recall"
            ]
            assert iv.low <= pop_recall <= iv.high
    assert abs(np.mean(ipw_est) - pop_recall) < 0.03
    assert np.mean(raw_est) - pop_recall > 0.2


def test_kappa_known_values():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 1])
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    # 2x2 table: both yes 4, both no 3, a-only 2, b-only 1 -> po=0.7, pe=0.6*0.5+0.4*0.5=0.5
    a = np.array([1] * 4 + [0] * 3 + [1] * 2 + [0] * 1)
    b = np.array([1] * 4 + [0] * 3 + [0] * 2 + [1] * 1)
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    iv = kappa_with_ci(a, b, n_resamples=500, seed=0)
    assert iv.low <= 0.4 <= iv.high and iv.n == 10


def test_mean_with_ci():
    x = np.array([0, 0, 1, 1, 0, 1, 0, 0, 0, 1], float)
    iv = mean_with_ci(x, n_resamples=500, seed=0)
    assert iv.value == pytest.approx(0.4) and iv.low < 0.4 < iv.high


def test_clean_fpr_threshold_uses_the_whole_budget():
    from robocheck.pipeline import clean_fpr_threshold

    scores = np.arange(50, dtype=float)  # 2% of 50 is exactly one episode
    t = clean_fpr_threshold(scores, 0.02)
    assert (scores > t).sum() == 1
    scores = np.arange(176, dtype=float)  # 2% of 176 is 3.52, so three episodes
    assert (scores > clean_fpr_threshold(scores, 0.02)).sum() == 3
    ties = np.array([0.0] * 95 + [5.0] * 5)  # a tie at the cut flags none of the tied scores
    assert (ties > clean_fpr_threshold(ties, 0.02)).sum() == 0
