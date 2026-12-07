"""Synthetic tasks whose true conditional distributions are known exactly.

Because p(y | x) is known, every method can be scored on its *exact* conditional coverage
P(y in C(x) | x) at each test point (no Monte-Carlo noise), and compared with an oracle that
uses the true distribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------- regression
@dataclass
class RegTask:
    """y = f(x) + sigma(x) * eps with heteroscedastic, right-skewed noise.

    eps is a standardised Gamma(2) variable (mean 0, variance 1, skewness sqrt(2)), so the
    optimal interval is both wider where |x0| is large and asymmetric around f(x).
    Covariate shift moves the mean of x0 under the test distribution; the density ratio is
    exp(shift * x0 - shift^2 / 2) exactly.
    """
    d: int = 8
    noise: str = "skewed"  # or "gaussian"

    def f(self, X):
        return 2 * np.sin(1.5 * X[:, 0]) + X[:, 1] - 0.5 * X[:, 2] ** 2 + 0.5 * X[:, 3] * X[:, 4]

    def sigma(self, X):
        return 0.1 + 0.7 * np.abs(X[:, 0])

    # noise distribution -------------------------------------------------------
    def _k(self):
        return 2.0

    def noise_sample(self, n, rng):
        if self.noise == "gaussian":
            return rng.standard_normal(n)
        k = self._k()
        return (rng.gamma(k, 1.0, n) - k) / np.sqrt(k)

    def noise_cdf(self, z):
        if self.noise == "gaussian":
            return stats.norm.cdf(z)
        k = self._k()
        return stats.gamma.cdf(z * np.sqrt(k) + k, k)

    def noise_ppf(self, p):
        if self.noise == "gaussian":
            return stats.norm.ppf(p)
        k = self._k()
        return (stats.gamma.ppf(p, k) - k) / np.sqrt(k)

    # sampling -----------------------------------------------------------------
    def sample_x(self, n, rng, shift: float = 0.0):
        X = rng.standard_normal((n, self.d))
        X[:, 0] += shift
        return X

    def sample(self, n, rng, shift: float = 0.0):
        X = self.sample_x(n, rng, shift)
        y = self.f(X) + self.sigma(X) * self.noise_sample(n, rng)
        return X, y

    def density_ratio(self, X, shift: float):
        """dQ/dP for the shifted test distribution (only x0 moves)."""
        return np.exp(shift * X[:, 0] - shift ** 2 / 2)

    # oracle ---------------------------------------------------------------------
    def oracle(self, X, alpha):
        """Equal-tailed interval from the true conditional distribution: exact coverage 1 - alpha at every x."""
        m, s = self.f(X), self.sigma(X)
        return m + s * self.noise_ppf(alpha / 2), m + s * self.noise_ppf(1 - alpha / 2)

    def cond_coverage(self, X, lo, hi):
        """Exact P(lo(x) <= y <= hi(x) | x) for each row of X."""
        m, s = self.f(X), self.sigma(X)
        with np.errstate(invalid="ignore"):
            c = self.noise_cdf((hi - m) / s) - self.noise_cdf((lo - m) / s)
        return np.clip(np.nan_to_num(c, nan=1.0), 0.0, 1.0)


# ----------------------------------------------------------------------------- classification
@dataclass
class ClsTask:
    """K-class problem with logits beta(x) * W2^T tanh(W1^T x).

    beta(x) = 0.4 + 1.6 |x0| makes difficulty vary strongly across the input space, which is what
    separates marginal from conditional coverage. The generator weights are fixed by `seed`.
    """
    K: int = 10
    d: int = 10
    hidden: int = 32
    seed: int = 1234
    W1: np.ndarray = field(init=False, repr=False)
    W2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        g = np.random.default_rng(self.seed)
        self.W1 = g.standard_normal((self.d, self.hidden)) / np.sqrt(self.d) * 1.5
        self.W2 = g.standard_normal((self.hidden, self.K)) / np.sqrt(self.hidden) * 3.0

    def logits(self, X):
        return (0.4 + 1.6 * np.abs(X[:, :1])) * (np.tanh(X @ self.W1) @ self.W2)

    def probs(self, X):
        z = self.logits(X)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def sample(self, n, rng):
        X = rng.standard_normal((n, self.d))
        P = self.probs(X)
        u = rng.random((n, 1))
        y = (P.cumsum(1) < u).sum(1)
        return X, np.minimum(y, self.K - 1)

    def bayes_accuracy(self, X):
        return float(self.probs(X).max(1).mean())


# ----------------------------------------------------------------------------- time series
def make_drift_series(T: int, rng, task: RegTask | None = None, regime_len=(800, 2500),
                      vol_levels=(0.5, 1.0, 2.0, 3.5), drift_amp: float = 1.0, drift_period: float = 9000.0):
    """A stream y_t = f(x_t) + drift(t) + v_t * sigma(x_t) * eps_t.

    v_t switches between volatility regimes at random times and drift(t) is a slow sinusoid,
    so any model fitted on the first block becomes miscalibrated in both directions over time.
    Returns X (T, d), y (T,), v (T,), drift (T,).
    """
    task = task or RegTask()
    X = task.sample_x(T, rng)
    v = np.empty(T)
    t = 0
    level = 1.0
    while t < T:
        L = int(rng.integers(*regime_len))
        v[t:t + L] = level
        t += L
        level = float(rng.choice([l for l in vol_levels if l != level]))
    v[:regime_len[0]] = 1.0  # the training block always starts in the nominal regime
    drift = drift_amp * np.sin(2 * np.pi * np.arange(T) / drift_period) * (np.arange(T) > regime_len[0])
    y = task.f(X) + drift + v * task.sigma(X) * task.noise_sample(T, rng)
    return X, y, v, drift
