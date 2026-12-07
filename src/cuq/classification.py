"""Conformal classification from scratch: prediction sets from any probabilistic classifier.

* LAC / "THR": score 1 - p_y(x) (Sadinle, Lei & Wasserman 2019) - smallest average sets
* APS: randomised adaptive prediction sets (Romano, Sesia & Candes 2020)
* RAPS: APS with a rank penalty (Angelopoulos, Bates, Malik & Jordan 2021)
* Mondrian (class-conditional) LAC: one quantile per class (Vovk 2012)
* naive: include classes until the model's own probability mass reaches 1 - alpha (no calibration)
All functions work on an (n, K) matrix of predicted probabilities.
"""
from __future__ import annotations

import numpy as np

from .regression import conformal_quantile


def _ranks(P):
    """0-based rank of every class when sorted by decreasing probability, and the mass strictly above it."""
    order = np.argsort(-P, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(P.shape[1])[None, :].repeat(len(P), 0), axis=1)
    sorted_p = np.take_along_axis(P, order, 1)
    above_sorted = np.cumsum(sorted_p, 1) - sorted_p
    above = np.take_along_axis(above_sorted, ranks, 1)
    return ranks, above


# ----------------------------------------------------------------------------- scores for every label
def lac_all(P):
    return 1.0 - P


def aps_all(P, U, lam: float = 0.0, k_reg: int = 0):
    """Randomised APS / RAPS score for every (x, label): mass above the label + U * p_label
    + lam * max(0, rank + 1 - k_reg)."""
    ranks, above = _ranks(P)
    s = above + U[:, None] * P
    if lam > 0:
        s = s + lam * np.maximum(0, ranks + 1 - k_reg)
    return s


def label_scores(S_all, y):
    return S_all[np.arange(len(y)), y]


# ----------------------------------------------------------------------------- calibrated predictors
class SetPredictor:
    name = "set"

    def calibrate(self, P, y, alpha, rng):
        raise NotImplementedError

    def predict(self, P, rng):
        raise NotImplementedError


class LAC(SetPredictor):
    name = "lac"

    def calibrate(self, P, y, alpha, rng):
        self.q = conformal_quantile(label_scores(lac_all(P), y), alpha)
        return self

    def predict(self, P, rng):
        return lac_all(P) <= self.q


class APS(SetPredictor):
    name = "aps"

    def __init__(self, lam: float = 0.0, k_reg: int = 0):
        self.lam, self.k_reg = lam, k_reg

    def calibrate(self, P, y, alpha, rng):
        S = aps_all(P, rng.random(len(P)), self.lam, self.k_reg)
        self.q = conformal_quantile(label_scores(S, y), alpha)
        return self

    def predict(self, P, rng):
        return aps_all(P, rng.random(len(P)), self.lam, self.k_reg) <= self.q


class RAPS(APS):
    """k_reg = the (1 - alpha) quantile of the true label's rank on a tuning split; lam picked from a grid
    to minimise mean set size on that split; the remaining calibration points give the quantile."""
    name = "raps"

    def __init__(self, lams=(0.001, 0.01, 0.05, 0.1, 0.2, 0.5), tune_frac: float = 0.3):
        super().__init__()
        self.lams, self.tune_frac = lams, tune_frac

    def calibrate(self, P, y, alpha, rng):
        n = len(y)
        idx = rng.permutation(n)
        t, c = idx[: int(self.tune_frac * n)], idx[int(self.tune_frac * n):]
        ranks, _ = _ranks(P[t])
        self.k_reg = int(np.quantile(label_scores(ranks, y[t]) + 1, 1 - alpha, method="higher"))
        best = None
        for lam in self.lams:
            # calibrate on half the tuning split, measure size on the other half
            h = len(t) // 2
            a = APS(lam, self.k_reg).calibrate(P[t[:h]], y[t[:h]], alpha, rng)
            size = a.predict(P[t[h:]], rng).sum(1).mean()
            if best is None or size < best[0]:
                best = (size, lam)
        self.lam = best[1]
        S = aps_all(P[c], rng.random(len(c)), self.lam, self.k_reg)
        self.q = conformal_quantile(label_scores(S, y[c]), alpha)
        return self


class MondrianLAC(SetPredictor):
    """Class-conditional coverage: a separate LAC quantile per class, so P(y in C | y = k) >= 1 - alpha."""
    name = "mondrian"

    def calibrate(self, P, y, alpha, rng):
        s = label_scores(lac_all(P), y)
        self.q = np.array([conformal_quantile(s[y == k], alpha) for k in range(P.shape[1])])
        return self

    def predict(self, P, rng):
        return lac_all(P) <= self.q[None, :]


class Naive(SetPredictor):
    """Trust the model: add classes in order of probability until their mass reaches 1 - alpha."""
    name = "naive"

    def calibrate(self, P, y, alpha, rng):
        self.alpha = alpha
        return self

    def predict(self, P, rng):
        _, above = _ranks(P)
        return above < 1 - self.alpha


def oracle_sets(P_true, alpha, rng):
    """Smallest-first sets from the TRUE probabilities, randomised on the boundary class so that each
    set has conditional coverage exactly 1 - alpha. The reference point for conditional coverage."""
    ranks, above = _ranks(P_true)
    inc = above + P_true <= 1 - alpha                     # fully inside
    boundary = (above < 1 - alpha) & ~inc                  # the class that crosses 1 - alpha
    frac = np.where(boundary, (1 - alpha - above) / np.maximum(P_true, 1e-12), 0)
    return inc | (boundary & (rng.random(P_true.shape[0])[:, None] < frac))
