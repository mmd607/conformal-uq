"""Conformal prediction on a non-exchangeable stream.

Adaptive conformal inference (ACI, Gibbs & Candes 2021) treats the miscoverage level as a control
variable: alpha_{t+1} = alpha_t + gamma * (alpha - err_t). Whatever the data do, the long-run error
rate satisfies |mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T).

All methods here consume a stream of non-conformity scores s_t (e.g. |y_t - mu(x_t)|) and output a
threshold q_t chosen before s_t is revealed; the interval is mu(x_t) +/- q_t, covered iff s_t <= q_t.
"""
from __future__ import annotations

import math

import numpy as np

from .regression import conformal_quantile


def run_stream(scores, alpha: float, method: str = "aci", window: int = 500, gamma: float = 0.005,
               warmup: int | None = None, gammas=(0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)):
    """method in {static, rolling, aci, agg}.

    static  - one quantile from the first `window` scores, never updated
    rolling - the (1 - alpha) conformal quantile of the last `window` scores
    aci     - rolling window, but at the adaptive level 1 - alpha_t
    agg     - several ACI experts with different gammas, combined by exponentially weighted averaging of
              their thresholds under the pinball loss (in the spirit of AgACI, Zaffran et al. 2022)
    Returns dict(q, err, alpha_t) over t = warmup .. T-1.
    """
    s = np.asarray(scores, dtype=float)
    T = len(s)
    w0 = window if warmup is None else warmup
    qs, errs, alphas = [], [], []
    if method == "static":
        q = conformal_quantile(s[:window], alpha)
        for t in range(w0, T):
            qs.append(q)
            errs.append(float(s[t] > q))
            alphas.append(alpha)
    elif method in ("rolling", "aci"):
        a = alpha
        for t in range(w0, T):
            level = alpha if method == "rolling" else a
            q = conformal_quantile(s[max(0, t - window):t], level)
            e = float(s[t] > q)
            qs.append(q)
            errs.append(e)
            alphas.append(a)
            if method == "aci":
                a = a + gamma * (alpha - e)
    elif method == "agg":
        G = np.asarray(gammas)
        a = np.full(len(G), alpha)
        logw = np.zeros(len(G))
        eta = None
        for t in range(w0, T):
            hist = s[max(0, t - window):t]
            qk = np.array([conformal_quantile(hist, ak) for ak in a])
            fin = np.isfinite(qk)
            cap = hist.max() * 2  # experts that ask for an infinite interval vote for a large finite one
            qk_c = np.where(fin, qk, np.where(qk > 0, cap, 0.0))
            wts = np.exp(logw - logw.max())
            wts /= wts.sum()
            q = float(wts @ qk_c)
            e = float(s[t] > q)
            qs.append(q)
            errs.append(e)
            alphas.append(float(wts @ a))
            # pinball loss of each expert at level 1 - alpha
            diff = s[t] - qk_c
            loss = np.maximum((1 - alpha) * diff, -alpha * diff)
            if eta is None:
                eta = 1.0 / max(hist.std(), 1e-6) * 0.5
            logw -= eta * loss
            ek = (s[t] > qk).astype(float)
            a = a + G * (alpha - ek)
    else:
        raise ValueError(method)
    return dict(q=np.array(qs), err=np.array(errs), alpha_t=np.array(alphas))


def aci_bound(alpha: float, gamma: float, T: int, alpha1: float | None = None) -> float:
    a1 = alpha if alpha1 is None else alpha1
    return (max(a1, 1 - a1) + gamma) / (gamma * T)


def rolling_coverage(err, width: int = 500):
    c = 1 - np.convolve(err, np.ones(width) / width, mode="valid")
    return c


def summarize(res, width: int = 500):
    q = res["q"]
    fin = np.isfinite(q) & (q > -math.inf)
    rc = rolling_coverage(res["err"], width)
    return dict(coverage=float(1 - res["err"].mean()),
                worst_window=float(rc.min()), best_window=float(rc.max()),
                frac_windows_below=float((rc < 0.85).mean()),
                median_width=float(np.median(2 * q[fin])) if fin.any() else math.inf,
                mean_width=float(np.mean(2 * q[fin])) if fin.any() else math.inf,
                frac_infinite=float((~np.isfinite(q)).mean()))
