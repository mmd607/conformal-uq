"""The benchmark experiments. Each returns a JSON-serialisable dict."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .classification import APS, LAC, RAPS, MondrianLAC, Naive, oracle_sets
from .data import ClsTask, RegTask, make_drift_series
from .online import aci_bound, rolling_coverage, run_stream, summarize
from .regression import (CQR, CVPlus, GaussianBand, Normalized, RawQuantile, SplitAbsolute, default_model,
                         effective_sample_size, weighted_interval)


def _bins(v, n_bins):
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n_bins - 1)


# ----------------------------------------------------------------------------- 1. regression benchmark
def regression_benchmark(seeds=range(10), n_train=4000, n_cal=2000, n_test=20000, alpha=0.1, n_bins=10,
                         max_iter=300, log=print):
    task = RegTask()
    names = ["gaussian", "raw-quantile", "split", "normalized", "cqr", "oracle"]
    rows = {k: [] for k in names}
    curves = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        Xtr, ytr = task.sample(n_train, rng)
        Xc, yc = task.sample(n_cal, rng)
        Xte = task.sample_x(n_test, rng)
        b = _bins(np.abs(Xte[:, 0]), n_bins)
        olo, ohi = task.oracle(Xte, alpha)
        o_width = float(np.mean(ohi - olo))
        point = default_model(seed, max_iter=max_iter).fit(Xtr, ytr)
        cqr = CQR(alpha, seed, max_iter).fit(Xtr, ytr)
        raw = RawQuantile(alpha, seed, max_iter)
        raw.lo_model, raw.hi_model = cqr.lo_model, cqr.hi_model  # same quantile models, no conformal step
        methods = {"gaussian": GaussianBand(point), "split": SplitAbsolute(point),  # share the point model
                   "normalized": Normalized(default_model(seed, max_iter=max_iter), seed=seed).fit(Xtr, ytr),
                   "cqr": cqr, "raw-quantile": raw}
        for name in names:
            t0 = time.time()
            if name == "oracle":
                lo, hi = olo, ohi
            else:
                m = methods[name].calibrate(Xc, yc, alpha)
                lo, hi = m.predict(Xte)
            cov = task.cond_coverage(Xte, lo, hi)
            by_bin = np.array([cov[b == j].mean() for j in range(n_bins)])
            rows[name].append(dict(coverage=float(cov.mean()), width=float(np.mean(hi - lo)),
                                   width_ratio=float(np.mean(hi - lo)) / o_width,
                                   worst_bin=float(by_bin.min()), best_bin=float(by_bin.max()),
                                   cond_dev=float(np.mean(np.abs(cov - (1 - alpha)))),
                                   seconds=time.time() - t0))
            if seed == seeds[0]:
                curves[name] = dict(by_bin=by_bin.tolist())
                if name in ("split", "cqr", "oracle", "normalized"):
                    # a 1-d slice: x0 varies, every other feature held at 0
                    Xs = np.zeros((200, task.d))
                    Xs[:, 0] = np.linspace(-2.5, 2.5, 200)
                    sl, sh = task.oracle(Xs, alpha) if name == "oracle" else methods[name].predict(Xs)
                    curves[name]["band"] = dict(x0=Xs[:, 0].tolist(), lo=sl.tolist(), hi=sh.tolist(),
                                                f=task.f(Xs).tolist())
        log(f"  seed {seed}: " + "  ".join(f"{k} {rows[k][-1]['coverage']:.3f}/{rows[k][-1]['width']:.2f}" for k in names))
    summary = {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v])))
                   for m in v[0]} for k, v in rows.items()}
    bin_centres = np.quantile(np.abs(task.sample_x(200000, np.random.default_rng(99))[:, 0]),
                              (np.arange(n_bins) + 0.5) / n_bins).tolist()
    return dict(alpha=alpha, n_train=n_train, n_cal=n_cal, n_test=n_test, seeds=len(list(seeds)), summary=summary,
                curves=curves, bin_centres=bin_centres)


# ----------------------------------------------------------------------------- 2. coverage is Beta-distributed
def coverage_distribution(n_cals=(20, 100, 500, 2500), trials=1000, alpha=0.1, n_pool=20000, n_eval=200000,
                          seed=0, max_iter=300, log=print):
    """Split conformal coverage *conditional on the calibration set* is Beta(k, n + 1 - k),
    k = ceil((n + 1)(1 - alpha)) (Vovk 2012). The coverage of each draw is computed exactly by
    integrating the known noise over a large evaluation set."""
    task = RegTask()
    rng = np.random.default_rng(seed)
    Xtr, ytr = task.sample(4000, rng)
    model = default_model(seed, max_iter=max_iter).fit(Xtr, ytr)
    Xp, yp = task.sample(n_pool, rng)
    sp = np.abs(yp - model.predict(Xp))
    Xe = task.sample_x(n_eval, rng)
    mu = model.predict(Xe)
    # coverage of mu +/- q as a function of q, on a grid -> interpolated lookup (coverage is smooth in q)
    grid = np.quantile(sp, np.linspace(0, 1, 801))
    grid = np.unique(np.r_[0.0, grid, grid[-1] * 3])
    cov_grid = np.array([task.cond_coverage(Xe, mu - q, mu + q).mean() for q in grid])
    out = {}
    for n in n_cals:
        k = math.ceil((n + 1) * (1 - alpha))
        covs = np.empty(trials)
        for t in range(trials):
            Xc, yc = task.sample(n, rng)  # a fresh i.i.d. calibration set every trial
            s = np.abs(yc - model.predict(Xc))
            q = np.partition(s, k - 1)[k - 1] if k <= n else math.inf
            covs[t] = 1.0 if not np.isfinite(q) else np.interp(q, grid, cov_grid)
        beta = stats.beta(k, n + 1 - k)
        ks = stats.kstest(covs, beta.cdf)
        out[str(n)] = dict(k=k, mean=float(covs.mean()), std=float(covs.std()), beta_mean=float(beta.mean()),
                           beta_std=float(beta.std()), p05=float(np.quantile(covs, 0.05)),
                           beta_p05=float(beta.ppf(0.05)), frac_below_target=float((covs < 1 - alpha).mean()),
                           ks_stat=float(ks.statistic), ks_p=float(ks.pvalue),
                           hist=np.histogram(covs, bins=40, range=(0.6, 1.0))[0].tolist())
        log(f"  n={n}: mean {covs.mean():.4f} (Beta {beta.mean():.4f})  std {covs.std():.4f} "
            f"(Beta {beta.std():.4f})  KS p={ks.pvalue:.2f}")
    return dict(alpha=alpha, trials=trials, results=out)


# ----------------------------------------------------------------------------- 3. small data: split vs CV+ / jackknife+
def small_data(ns=(100, 200, 500, 1000), trials=30, alpha=0.1, jackknife_max_n=200, n_test=5000, log=print):
    task = RegTask()
    out = {}
    for n in ns:
        rows = {}
        for t in range(trials):
            rng = np.random.default_rng(1000 + t)
            X, y = task.sample(n, rng)
            Xte = task.sample_x(n_test, rng)
            mdl = lambda: default_model(t, max_iter=100)
            h = n // 2
            meths = {"split": SplitAbsolute(mdl()).fit(X[:h], y[:h]).calibrate(X[h:], y[h:], alpha),
                     "cv+ (K=10)": CVPlus(mdl(), 10, t).fit(X, y).calibrate(X, y, alpha)}
            if n <= jackknife_max_n:
                meths["jackknife+"] = CVPlus(mdl(), None, t).fit(X, y).calibrate(X, y, alpha)
            for name, m in meths.items():
                lo, hi = m.predict(Xte)
                cov = task.cond_coverage(Xte, lo, hi).mean()
                rows.setdefault(name, []).append((cov, float(np.median(hi - lo))))
        out[str(n)] = {k: dict(coverage=float(np.mean([c for c, _ in v])), coverage_std=float(np.std([c for c, _ in v])),
                               min_coverage=float(np.min([c for c, _ in v])),
                               width=float(np.mean([w for _, w in v]))) for k, v in rows.items()}
        log(f"  n={n}: " + "  ".join(f"{k} {v['coverage']:.3f}/{v['width']:.2f}" for k, v in out[str(n)].items()))
    return dict(alpha=alpha, trials=trials, results=out)


# ----------------------------------------------------------------------------- 4. covariate shift
def covariate_shift(shifts=(0.0, 0.5, 1.0, 1.5, 2.0), seeds=range(10), n_train=4000, n_cal=2000, n_test=10000,
                    n_unlabeled=5000, alpha=0.1, max_iter=300, log=print):
    task = RegTask()
    out = {}
    for sh in shifts:
        rows = {}
        for seed in seeds:
            rng = np.random.default_rng(500 + seed)
            Xtr, ytr = task.sample(n_train, rng)
            Xc, yc = task.sample(n_cal, rng)
            Xte = task.sample_x(n_test, rng, sh)
            Xu = task.sample_x(n_unlabeled, rng, sh)  # unlabeled sample from the test distribution
            split = SplitAbsolute(default_model(seed, max_iter=max_iter)).fit(Xtr, ytr).calibrate(Xc, yc, alpha)
            cqr = CQR(alpha, seed, max_iter).fit(Xtr, ytr).calibrate(Xc, yc, alpha)
            # estimated density ratio: probabilistic classifier calibration-vs-unlabeled-test
            clf = LogisticRegression(max_iter=1000).fit(np.r_[Xc, Xu], np.r_[np.zeros(n_cal), np.ones(n_unlabeled)])
            ratio = lambda X: (lambda p: p / (1 - p) * n_cal / n_unlabeled)(clf.predict_proba(X)[:, 1])
            res = {"split": split.predict(Xte), "cqr": cqr.predict(Xte),
                   "weighted split (true w)": weighted_interval(split, Xc, yc, Xte, task.density_ratio(Xc, sh),
                                                                task.density_ratio(Xte, sh), alpha),
                   "weighted split (est. w)": weighted_interval(split, Xc, yc, Xte, ratio(Xc), ratio(Xte), alpha),
                   "weighted cqr (est. w)": weighted_interval(cqr, Xc, yc, Xte, ratio(Xc), ratio(Xte), alpha)}
            for name, (lo, hi) in res.items():
                cov = task.cond_coverage(Xte, lo, hi)
                fin = np.isfinite(hi - lo)
                rows.setdefault(name, []).append((cov.mean(), float(np.median(hi - lo)), float((~fin).mean())))
            rows.setdefault("_ess", []).append((effective_sample_size(task.density_ratio(Xc, sh)), 0, 0))
        ess = float(np.mean([r[0] for r in rows.pop("_ess")]))
        out[str(sh)] = dict(ess_true_w=ess, methods={k: dict(coverage=float(np.mean([r[0] for r in v])),
                                                             median_width=float(np.median([r[1] for r in v])),
                                                             frac_infinite=float(np.mean([r[2] for r in v])))
                                                     for k, v in rows.items()})
        log(f"  shift {sh}: ESS {ess:.0f}  " + "  ".join(f"{k} {v['coverage']:.3f}" for k, v in out[str(sh)]["methods"].items()))
    return dict(alpha=alpha, n_cal=n_cal, results=out)


# ----------------------------------------------------------------------------- 5. classification
def classification(seeds=range(5), n_train=20000, n_cal=5000, n_test=20000, alpha=0.1, hidden=(128, 128),
                   max_iter=60, log=print):
    task = ClsTask()
    names = ["naive", "lac", "aps", "raps", "mondrian", "oracle"]
    rows = {k: [] for k in names}
    extra = []
    by_size_plot = {}
    for seed in seeds:
        rng = np.random.default_rng(2000 + seed)
        Xtr, ytr = task.sample(n_train, rng)
        Xc, yc = task.sample(n_cal, rng)
        Xte, yte = task.sample(n_test, rng)
        Pt = task.probs(Xte)
        clf = MLPClassifier(hidden, max_iter=max_iter, random_state=seed, early_stopping=False, alpha=1e-4,
                            learning_rate_init=1e-3, batch_size=256)
        clf.fit(Xtr, ytr)
        Pc, Pte = clf.predict_proba(Xc), clf.predict_proba(Xte)
        nll = float(-np.mean(np.log(np.maximum(Pte[np.arange(n_test), yte], 1e-12))))
        conf = Pte.max(1)
        extra.append(dict(model_acc=float((Pte.argmax(1) == yte).mean()), bayes_acc=task.bayes_accuracy(Xte),
                          nll=nll, mean_confidence=float(conf.mean())))
        diff = _bins(np.abs(Xte[:, 0]), 5)  # difficulty strata: logits scale with |x0|
        for name in names:
            if name == "oracle":
                S = oracle_sets(Pt, alpha, rng)
            else:
                m = {"naive": Naive(), "lac": LAC(), "aps": APS(), "raps": RAPS(), "mondrian": MondrianLAC()}[name]
                m.calibrate(Pc, yc, alpha, rng)
                S = m.predict(Pte, rng)
            cov_x = (S * Pt).sum(1)  # exact conditional coverage at each test point
            size = S.sum(1)
            # class-conditional coverage: P(y in C | y = k) = E[p_k(x) 1{k in C(x)}] / E[p_k(x)]
            cls_cov = (S * Pt).sum(0) / Pt.sum(0)
            sizes = np.clip(size, 0, 4)
            # size-stratified coverage over non-empty sets (empty sets cover nothing by definition; reported separately)
            size_cov = {int(s): float(cov_x[sizes == s].mean()) for s in np.unique(sizes)
                        if s > 0 and (sizes == s).sum() >= 100}
            diff_cov = np.array([cov_x[diff == j].mean() for j in range(5)])
            rows[name].append(dict(coverage=float(cov_x.mean()), size=float(size.mean()), empty=float((size == 0).mean()),
                                   worst_class=float(cls_cov.min()), worst_difficulty=float(diff_cov.min()),
                                   sscv=float(max(abs(v - (1 - alpha)) for v in size_cov.values()))))
            if seed == seeds[0]:
                by_size_plot[name] = dict(difficulty=diff_cov.tolist(), size_by_difficulty=[float(size[diff == j].mean()) for j in range(5)])
        log(f"  seed {seed}: acc {extra[-1]['model_acc']:.3f} (Bayes {extra[-1]['bayes_acc']:.3f})  " +
            "  ".join(f"{k} {rows[k][-1]['coverage']:.3f}/{rows[k][-1]['size']:.2f}" for k in names))
    summary = {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))) for m in v[0]}
               for k, v in rows.items()}
    model = {m: float(np.mean([e[m] for e in extra])) for m in extra[0]}
    return dict(alpha=alpha, K=task.K, n_cal=n_cal, model=model, summary=summary, curves=by_size_plot)


# ----------------------------------------------------------------------------- 6. drifting stream
def online(seeds=range(5), T=30000, n_train=2000, alpha=0.1, window=500, max_iter=300, log=print):
    task = RegTask()
    methods = {"static": dict(method="static"), "rolling": dict(method="rolling"),
               "aci (g=0.005)": dict(method="aci", gamma=0.005), "aci (g=0.05)": dict(method="aci", gamma=0.05),
               "agg-aci": dict(method="agg")}
    rows = {k: [] for k in methods}
    trace = {}
    for seed in seeds:
        rng = np.random.default_rng(3000 + seed)
        X, y, v, drift = make_drift_series(T + n_train, rng, task)
        model = default_model(seed, max_iter=max_iter).fit(X[:n_train], y[:n_train])
        s = np.abs(y[n_train:] - model.predict(X[n_train:]))
        for name, kw in methods.items():
            r = run_stream(s, alpha, window=window, **kw)
            rows[name].append(summarize(r, window))
            if seed == seeds[0]:
                trace[name] = dict(rolling_coverage=rolling_coverage(r["err"], window)[::50].tolist(),
                                   width=(2 * np.where(np.isfinite(r["q"]), r["q"], np.nan))[::50].tolist())
        if seed == seeds[0]:
            trace["_vol"] = v[n_train + window::50].tolist()
        log(f"  seed {seed}: " + "  ".join(f"{k} {rows[k][-1]['coverage']:.3f}/{rows[k][-1]['worst_window']:.2f}" for k in methods))
    summary = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in rows.items()}
    return dict(alpha=alpha, T=T, window=window, aci_bound_g0005=aci_bound(alpha, 0.005, T - window),
                summary=summary, trace=trace)
