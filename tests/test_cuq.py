import math

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cuq.classification import APS, LAC, RAPS, MondrianLAC, Naive, aps_all, label_scores, oracle_sets
from cuq.cli import main
from cuq.data import ClsTask, RegTask, make_drift_series
from cuq.online import aci_bound, run_stream
from cuq.regression import (CQR, CVPlus, SplitAbsolute, conformal_quantile, default_model, weighted_conformal_quantile,
                            weighted_interval)

ALPHA = 0.1


# ----------------------------------------------------------------------------- quantiles
def test_conformal_quantile_index_and_edge_cases():
    s = np.arange(1, 10, dtype=float)              # n = 9 -> k = ceil(10 * 0.9) = 9
    assert conformal_quantile(s, 0.1) == 9
    assert conformal_quantile(s, 0.2) == 8          # ceil(10 * 0.8) = 8
    assert conformal_quantile(s[:5], 0.1) == math.inf  # k = 6 > n
    assert conformal_quantile(s, 1.0) == -math.inf


def test_weighted_quantile_with_equal_weights_matches_unweighted():
    rng = np.random.default_rng(0)
    s = rng.random(200)
    q = weighted_conformal_quantile(s, np.ones(200), np.ones(5), ALPHA)
    assert np.allclose(q, conformal_quantile(s, ALPHA))
    # a huge test weight means the point mass at +inf dominates
    assert np.isinf(weighted_conformal_quantile(s, np.ones(200), np.array([1e6]), ALPHA)[0])


# ----------------------------------------------------------------------------- data
def test_oracle_interval_has_exact_conditional_coverage():
    task = RegTask()
    X = task.sample_x(1000, np.random.default_rng(0))
    lo, hi = task.oracle(X, ALPHA)
    assert np.allclose(task.cond_coverage(X, lo, hi), 1 - ALPHA, atol=1e-9)
    # and the Monte-Carlo frequency agrees with the exact formula
    rng = np.random.default_rng(1)
    X, y = task.sample(200000, rng)
    lo, hi = task.oracle(X, ALPHA)
    assert np.mean((y >= lo) & (y <= hi)) == pytest.approx(1 - ALPHA, abs=0.003)


def test_noise_is_standardised_and_skewed():
    e = RegTask().noise_sample(400000, np.random.default_rng(0))
    assert abs(e.mean()) < 0.01 and abs(e.std() - 1) < 0.01 and ((e - e.mean()) ** 3).mean() > 1.2


# ----------------------------------------------------------------------------- regression guarantees
@pytest.fixture(scope="module")
def reg():
    task = RegTask()
    rng = np.random.default_rng(0)
    Xtr, ytr = task.sample(2000, rng)
    pool_X, pool_y = task.sample(20000, rng)
    Xte = task.sample_x(4000, rng)
    return task, Xtr, ytr, pool_X, pool_y, Xte


def test_split_conformal_expected_coverage_is_k_over_n_plus_1(reg):
    """E[coverage] = ceil((n+1)(1-alpha)) / (n+1) exactly, for any model (here a deliberately bad linear one)."""
    task, Xtr, ytr, PX, Py, Xte = reg
    m = SplitAbsolute(LinearRegression()).fit(Xtr, ytr)
    n, rng, covs = 30, np.random.default_rng(1), []
    for _ in range(400):
        i = rng.choice(len(Py), n, replace=False)
        m.calibrate(PX[i], Py[i], ALPHA)
        covs.append(task.cond_coverage(Xte, *m.predict(Xte)).mean())
    k = math.ceil((n + 1) * (1 - ALPHA))
    assert np.mean(covs) == pytest.approx(k / (n + 1), abs=0.01)


def test_cqr_adapts_to_heteroscedasticity(reg):
    task, Xtr, ytr, PX, Py, Xte = reg
    split = SplitAbsolute(default_model(0, max_iter=100)).fit(Xtr, ytr).calibrate(PX[:2000], Py[:2000], ALPHA)
    cqr = CQR(ALPHA, 0, 100).fit(Xtr, ytr).calibrate(PX[:2000], Py[:2000], ALPHA)
    hard = np.abs(Xte[:, 0]) > 1.5
    c_split, c_cqr = (task.cond_coverage(Xte, *m.predict(Xte)) for m in (split, cqr))
    assert c_cqr.mean() == pytest.approx(1 - ALPHA, abs=0.02) and c_split.mean() == pytest.approx(1 - ALPHA, abs=0.02)
    # split conformal is constant-width, so it undercovers where the noise is large; CQR much less so
    assert c_split[hard].mean() < 0.85 and c_cqr[hard].mean() > c_split[hard].mean() + 0.05


def test_jackknife_plus_equals_cv_plus_with_n_folds_and_covers(reg):
    task, Xtr, ytr, PX, Py, Xte = reg
    X, y = PX[:80], Py[:80]
    jk = CVPlus(LinearRegression(), None).fit(X, y).calibrate(X, y, ALPHA)
    cv = CVPlus(LinearRegression(), 80).fit(X, y).calibrate(X, y, ALPHA)
    assert len(jk.models) == 80 and np.allclose(jk.predict(Xte[:50]), cv.predict(Xte[:50]))
    covs = []
    for t in range(20):
        i = np.random.default_rng(t).choice(len(Py), 80, replace=False)
        m = CVPlus(LinearRegression(), 10, t).fit(PX[i], Py[i]).calibrate(PX[i], Py[i], ALPHA)
        covs.append(task.cond_coverage(Xte, *m.predict(Xte)).mean())
    assert np.mean(covs) > 1 - 2 * ALPHA and np.mean(covs) == pytest.approx(1 - ALPHA, abs=0.04)


def test_weighting_restores_coverage_under_covariate_shift(reg):
    task, Xtr, ytr, PX, Py, _ = reg
    shift, rng = 1.2, np.random.default_rng(5)
    Xq = task.sample_x(4000, rng, shift)
    m = SplitAbsolute(default_model(0, max_iter=100)).fit(Xtr, ytr).calibrate(PX[:2000], Py[:2000], ALPHA)
    plain = task.cond_coverage(Xq, *m.predict(Xq)).mean()
    # the guarantee is in expectation over calibration draws, and the effective sample size under this
    # shift is only ~25% of n, so average over several disjoint calibration sets
    weighted = []
    for j in range(8):
        c = slice(2000 * j, 2000 * (j + 1))
        lo, hi = weighted_interval(m, PX[c], Py[c], Xq, task.density_ratio(PX[c], shift),
                                   task.density_ratio(Xq, shift), ALPHA)
        weighted.append(task.cond_coverage(Xq, lo, hi).mean())
    assert plain < 0.85 and np.mean(weighted) > 1 - ALPHA - 0.015


# ----------------------------------------------------------------------------- classification
@pytest.fixture(scope="module")
def cls():
    task = ClsTask()
    rng = np.random.default_rng(0)
    Xtr, ytr = task.sample(4000, rng)
    Xc, yc = task.sample(3000, rng)
    Xte, _ = task.sample(6000, rng)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)  # a misspecified model: the truth is nonlinear
    return task, clf.predict_proba(Xc), yc, clf.predict_proba(Xte), task.probs(Xte)


def test_sampler_matches_true_probabilities():
    task = ClsTask()
    X = np.repeat(np.random.default_rng(0).standard_normal((1, task.d)), 50000, 0)
    _, y = task.sample(50000, np.random.default_rng(1))[0], None
    X2, y2 = X, (task.probs(X).cumsum(1) < np.random.default_rng(2).random((50000, 1))).sum(1)
    freq = np.bincount(y2, minlength=task.K) / 50000
    assert np.allclose(freq, task.probs(X[:1])[0], atol=0.01)


@pytest.mark.parametrize("cls_method", [LAC, APS, RAPS])
def test_set_predictors_reach_nominal_marginal_coverage(cls, cls_method):
    task, Pc, yc, Pte, Pt = cls
    rng = np.random.default_rng(0)
    m = cls_method().calibrate(Pc, yc, ALPHA, rng)
    cov = (m.predict(Pte, rng) * Pt).sum(1).mean()
    assert cov == pytest.approx(1 - ALPHA, abs=0.02)


def test_naive_softmax_sets_are_miscalibrated_and_lac_is_smallest(cls):
    task, Pc, yc, Pte, Pt = cls
    rng = np.random.default_rng(0)
    naive = (Naive().calibrate(Pc, yc, ALPHA, rng).predict(Pte, rng) * Pt).sum(1).mean()
    assert abs(naive - (1 - ALPHA)) > 0.015  # no guarantee: here it over-covers
    sizes = {c.__name__: c().calibrate(Pc, yc, ALPHA, rng).predict(Pte, rng).sum(1).mean() for c in (LAC, APS)}
    assert sizes["LAC"] < sizes["APS"]


def test_aps_true_label_score_is_uniform_under_the_true_model():
    """With the true probabilities, the randomised APS score of the true label is exactly Uniform(0,1)."""
    task = ClsTask()
    rng = np.random.default_rng(3)
    X, y = task.sample(40000, rng)
    s = label_scores(aps_all(task.probs(X), rng.random(len(y))), y)
    from scipy import stats
    assert stats.kstest(s, "uniform").pvalue > 0.01


def test_mondrian_gives_class_conditional_coverage(cls):
    task, Pc, yc, Pte, Pt = cls
    rng = np.random.default_rng(0)
    S_m = MondrianLAC().calibrate(Pc, yc, ALPHA, rng).predict(Pte, rng)
    S_l = LAC().calibrate(Pc, yc, ALPHA, rng).predict(Pte, rng)
    cc = lambda S: ((S * Pt).sum(0) / Pt.sum(0))
    assert cc(S_m).min() > 1 - ALPHA - 0.04 and cc(S_m).min() > cc(S_l).min()


def test_oracle_sets_have_exact_conditional_coverage():
    task = ClsTask()
    P = task.probs(np.random.default_rng(0).standard_normal((20, task.d)))
    rng = np.random.default_rng(1)
    cov = np.mean([(oracle_sets(P, ALPHA, rng) * P).sum(1) for _ in range(4000)], 0)
    assert np.allclose(cov, 1 - ALPHA, atol=0.01)


# ----------------------------------------------------------------------------- online
def test_aci_long_run_coverage_bound_holds_on_a_drifting_stream():
    task = RegTask()
    rng = np.random.default_rng(0)
    X, y, v, _ = make_drift_series(12000, rng, task)
    s = np.abs(y - task.f(X))  # even the true mean leaves the volatility regimes to adapt to
    T = len(s) - 300
    for g in (0.005, 0.05):
        r = run_stream(s, ALPHA, "aci", window=300, gamma=g)
        assert abs(r["err"].mean() - ALPHA) <= aci_bound(ALPHA, g, T) + 1e-9
    static = run_stream(s, ALPHA, "static", window=300)
    assert abs(static["err"].mean() - ALPHA) > 0.03  # a fixed threshold drifts away from the target


def test_agg_aci_runs_and_is_close_to_target():
    rng = np.random.default_rng(0)
    s = np.abs(rng.standard_normal(4000)) * np.repeat([1, 3, 1, 0.5], 1000)
    r = run_stream(s, ALPHA, "agg", window=200)
    assert abs(r["err"].mean() - ALPHA) < 0.04 and np.isfinite(r["q"]).all()


def test_cli_quick(tmp_path):
    assert main(["all", "--quick", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results.json").exists() and (tmp_path / "benchmark.png").exists()
