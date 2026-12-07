"""Conformal regression from scratch.

* split conformal with absolute residuals (Vovk et al. 2005; Lei et al. 2018)
* normalised / locally-weighted conformal (Papadopoulos et al. 2008)
* conformalised quantile regression, CQR (Romano, Patterson & Candes 2019)
* CV+ and jackknife+ (Barber, Candes, Ramdas & Tibshirani 2021)
* weighted conformal prediction under covariate shift (Tibshirani, Barber, Candes & Ramdas 2019)
plus two uncalibrated baselines: raw quantile regression and a homoscedastic Gaussian band.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def default_model(seed=0, loss="squared_error", quantile=None, max_iter=300):
    kw = dict(loss=loss, max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
              random_state=seed)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that exceeds n, -inf if it is below 1."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    if k > n:
        return math.inf
    if k < 1:
        return -math.inf
    return float(np.partition(s, k - 1)[k - 1])


def weighted_conformal_quantile(scores, w_cal, w_test, alpha: float):
    """Per-test-point quantile of sum_i p_i delta_{s_i} + p_test delta_{+inf}, with p proportional to the
    density ratio (Tibshirani et al. 2019). Vectorised over test points."""
    order = np.argsort(scores)
    s_sorted, cw = np.asarray(scores)[order], np.cumsum(np.asarray(w_cal)[order])
    target = (1 - alpha) * (cw[-1] + np.asarray(w_test))
    idx = np.searchsorted(cw, target - 1e-12 * cw[-1], side="left")
    q = np.full(len(idx), np.inf)
    ok = idx < len(s_sorted)
    q[ok] = s_sorted[idx[ok]]
    return q


def effective_sample_size(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


# ----------------------------------------------------------------------------- split methods
class Method:
    name = "method"

    def fit(self, X, y):
        return self

    def calibrate(self, X, y, alpha):
        return self

    def predict(self, X):
        raise NotImplementedError

    # scores are what the conformal step ranks; used by the weighted variant
    def scores(self, X, y):
        raise NotImplementedError

    def interval_from_q(self, X, q):
        raise NotImplementedError


class SplitAbsolute(Method):
    """C(x) = mu(x) +/- q, q the conformal quantile of |y - mu(x)| on the calibration set."""
    name = "split"

    def __init__(self, model=None):
        self.model = model if model is not None else default_model()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def scores(self, X, y):
        return np.abs(y - self.model.predict(X))

    def calibrate(self, X, y, alpha):
        self.q = conformal_quantile(self.scores(X, y), alpha)
        return self

    def interval_from_q(self, X, q):
        mu = self.model.predict(X)
        return mu - q, mu + q

    def predict(self, X):
        return self.interval_from_q(X, self.q)


class Normalized(SplitAbsolute):
    """Score |y - mu(x)| / s(x), where s(x) is a second model fit to out-of-fold absolute residuals."""
    name = "normalized"

    def __init__(self, model=None, scale_model=None, folds=5, seed=0):
        super().__init__(model)
        self.scale_model = scale_model if scale_model is not None else default_model(seed + 1)
        self.folds, self.seed = folds, seed

    def fit(self, X, y):
        oof = np.empty(len(y))
        for tr, te in KFold(self.folds, shuffle=True, random_state=self.seed).split(X):
            oof[te] = clone(self.model).fit(X[tr], y[tr]).predict(X[te])
        self.model.fit(X, y)
        self.scale_model.fit(X, np.abs(y - oof))
        return self

    def _s(self, X):
        return np.maximum(self.scale_model.predict(X), 1e-2)

    def scores(self, X, y):
        return np.abs(y - self.model.predict(X)) / self._s(X)

    def interval_from_q(self, X, q):
        mu, s = self.model.predict(X), self._s(X)
        return mu - q * s, mu + q * s


class CQR(Method):
    """Conformalised quantile regression: score max(lo(x) - y, y - hi(x)); C(x) = [lo - q, hi + q]."""
    name = "cqr"

    def __init__(self, alpha_fit=0.1, seed=0, max_iter=300):
        self.lo_model = default_model(seed, "quantile", alpha_fit / 2, max_iter)
        self.hi_model = default_model(seed, "quantile", 1 - alpha_fit / 2, max_iter)

    def fit(self, X, y):
        self.lo_model.fit(X, y)
        self.hi_model.fit(X, y)
        return self

    def _band(self, X):
        lo, hi = self.lo_model.predict(X), self.hi_model.predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def scores(self, X, y):
        lo, hi = self._band(X)
        return np.maximum(lo - y, y - hi)

    def calibrate(self, X, y, alpha):
        self.q = conformal_quantile(self.scores(X, y), alpha)
        return self

    def interval_from_q(self, X, q):
        lo, hi = self._band(X)
        return lo - q, hi + q

    def predict(self, X):
        return self.interval_from_q(X, self.q)


class RawQuantile(CQR):
    """Uncalibrated baseline: the quantile-regression band as-is (no conformal step)."""
    name = "raw-quantile"

    def calibrate(self, X, y, alpha):
        self.q = 0.0
        return self


class GaussianBand(SplitAbsolute):
    """Uncalibrated baseline: mu(x) +/- z_{1-alpha/2} * RMSE on the calibration set (assumes
    homoscedastic Gaussian noise)."""
    name = "gaussian"

    def calibrate(self, X, y, alpha):
        rmse = float(np.sqrt(np.mean((y - self.model.predict(X)) ** 2)))
        self.q = stats.norm.ppf(1 - alpha / 2) * rmse
        return self


# ----------------------------------------------------------------------------- weighted (covariate shift)
def weighted_interval(method: Method, X_cal, y_cal, X_test, w_cal, w_test, alpha):
    """Weighted split conformal for any split method: per-test-point quantile, then that method's
    interval shape. Returns lo, hi (inf where the weighted quantile is +inf)."""
    q = weighted_conformal_quantile(method.scores(X_cal, y_cal), w_cal, w_test, alpha)
    finite = np.isfinite(q)
    lo, hi = np.full(len(q), -np.inf), np.full(len(q), np.inf)
    if finite.any():
        l, h = method.interval_from_q(X_test[finite], q[finite])
        lo[finite], hi[finite] = l, h
    return lo, hi


# ----------------------------------------------------------------------------- CV+ / jackknife+
def _q_hi(v, alpha, axis=0):
    """ceil((1-alpha)(n+1))-th smallest along axis (inf if out of range)."""
    n = v.shape[axis]
    k = math.ceil((1 - alpha) * (n + 1) - 1e-12)
    if k > n:
        return np.full(np.delete(v.shape, axis), np.inf)
    return np.partition(v, k - 1, axis=axis).take(k - 1, axis=axis)


def _q_lo(v, alpha, axis=0):
    """floor(alpha(n+1))-th smallest along axis (-inf if it is 0)."""
    n = v.shape[axis]
    k = math.floor(alpha * (n + 1) + 1e-12)
    if k < 1:
        return np.full(np.delete(v.shape, axis), -np.inf)
    return np.partition(v, k - 1, axis=axis).take(k - 1, axis=axis)


class CVPlus:
    """CV+ (K folds) and jackknife+ (K = n). Uses every point for both training and calibration;
    guaranteed coverage is 1 - 2 alpha (jackknife+) / 1 - 2 alpha - sqrt(2/n) (CV+), and in practice
    is close to 1 - alpha."""

    def __init__(self, model=None, K: int = 10, seed: int = 0):
        self.model = model if model is not None else default_model(seed)
        self.K, self.seed = K, seed
        self.name = "jackknife+" if K is None else f"cv+ (K={K})"

    def fit(self, X, y):
        n = len(y)
        K = n if self.K is None else self.K
        self.fold = np.empty(n, dtype=int)
        self.models = []
        splitter = KFold(K, shuffle=True, random_state=self.seed)
        self.R = np.empty(n)
        for k, (tr, te) in enumerate(splitter.split(X)):
            m = clone(self.model).fit(X[tr], y[tr])
            self.models.append(m)
            self.fold[te] = k
            self.R[te] = np.abs(y[te] - m.predict(X[te]))
        return self

    def calibrate(self, X, y, alpha):
        self.alpha = alpha
        return self

    def predict(self, X, chunk: int = 2000):
        mu_k = np.stack([m.predict(X) for m in self.models])  # (K, m)
        lo, hi = np.empty(len(X)), np.empty(len(X))
        for s in range(0, len(X), chunk):
            mu = mu_k[self.fold, s:s + chunk]                   # (n, chunk)
            lo[s:s + chunk] = _q_lo(mu - self.R[:, None], self.alpha)
            hi[s:s + chunk] = _q_hi(mu + self.R[:, None], self.alpha)
        return lo, hi
