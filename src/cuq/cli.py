"""Command line: `cuq all` runs every experiment and writes results.json + benchmark.png."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import experiments as E


def _plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = res["alpha"]
    col = {"gaussian": "#9e9e9e", "raw-quantile": "#d4a017", "split": "#1f77b4", "normalized": "#9467bd",
           "cqr": "#2ca02c", "oracle": "#000000"}

    # (a) bands along x0
    r = res["regression"]
    p = ax[0, 0]
    p.plot(r["curves"]["oracle"]["band"]["x0"], r["curves"]["oracle"]["band"]["f"], color="0.6", lw=0.8, label="f(x)")
    for k in ("split", "cqr", "oracle"):
        b = r["curves"][k]["band"]
        p.plot(b["x0"], b["lo"], color=col[k], lw=1.3 if k != "oracle" else 1.8, ls="--" if k == "oracle" else "-",
               label=k)
        p.plot(b["x0"], b["hi"], color=col[k], lw=1.3 if k != "oracle" else 1.8, ls="--" if k == "oracle" else "-")
    p.set(title="(a) 90% intervals on a slice (x1..x7 = 0)", xlabel="x0", ylabel="y")
    p.legend(fontsize=8)

    # (b) conditional coverage by |x0| decile
    p = ax[0, 1]
    xc = r["bin_centres"]
    for k in ("gaussian", "raw-quantile", "split", "normalized", "cqr", "oracle"):
        p.plot(xc, r["curves"][k]["by_bin"], "o-", ms=3, color=col[k], label=k)
    p.axhline(1 - a, color="k", lw=0.8, ls=":")
    p.set(title="(b) exact conditional coverage by |x0| decile", xlabel="|x0| (noise scale grows with it)",
          ylabel="P(y in C(x) | x)", ylim=(0.55, 1.01))
    p.legend(fontsize=7, ncol=2)

    # (c) Beta law
    p = ax[0, 2]
    from scipy import stats
    edges = np.linspace(0.6, 1.0, 41)
    for (n, v), c in zip(res["coverage_distribution"]["results"].items(), ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]):
        h = np.array(v["hist"], float)
        h = h / h.sum() / (edges[1] - edges[0])
        p.step(edges[:-1], h, where="post", color=c, label=f"n={n}")
        xs = np.linspace(0.6, 1.0, 400)
        p.plot(xs, stats.beta(v["k"], int(n) + 1 - v["k"]).pdf(xs), color=c, lw=0.8, ls="--")
    p.axvline(1 - a, color="k", lw=0.8, ls=":")
    p.set(title="(c) coverage given the calibration set: empirical vs Beta (dashed)", xlabel="coverage", ylabel="density")
    p.legend(fontsize=8)

    # (d) covariate shift
    p = ax[1, 0]
    cs = res["covariate_shift"]["results"]
    shifts = [float(s) for s in cs]
    for k, c in zip(["split", "cqr", "weighted split (true w)", "weighted split (est. w)", "weighted cqr (est. w)"],
                    ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#8c564b"]):
        p.plot(shifts, [cs[s]["methods"][k]["coverage"] for s in cs], "o-", color=c, label=k)
    p.axhline(1 - a, color="k", lw=0.8, ls=":")
    p.set(title="(d) covariate shift: mean of x0 moves at test time", xlabel="shift in x0", ylabel="test coverage")
    p.legend(fontsize=7)

    # (e) classification: coverage by difficulty
    p = ax[1, 1]
    cl = res["classification"]["curves"]
    cc = {"naive": "#9e9e9e", "lac": "#1f77b4", "aps": "#2ca02c", "raps": "#ff7f0e", "mondrian": "#9467bd",
          "oracle": "#000000"}
    for k, v in cl.items():
        p.plot(range(1, 6), v["difficulty"], "o-", color=cc[k], label=k)
    p.axhline(1 - a, color="k", lw=0.8, ls=":")
    p.set(title="(e) classification: coverage by |x0| quintile (1 = hardest)", xlabel="difficulty stratum",
          ylabel="exact coverage", xticks=range(1, 6))
    p.legend(fontsize=7, ncol=2)

    # (f) online
    p = ax[1, 2]
    tr = res["online"]["trace"]
    for k, c in zip(["static", "rolling", "aci (g=0.005)", "agg-aci"], ["#9e9e9e", "#1f77b4", "#d62728", "#2ca02c"]):
        y = tr[k]["rolling_coverage"]
        p.plot(np.arange(len(y)) * 50, y, color=c, lw=1, label=k)
    p.axhline(1 - a, color="k", lw=0.8, ls=":")
    p2 = p.twinx()
    vol = tr["_vol"]
    p2.fill_between(np.arange(len(vol)) * 50, vol, color="0.92", step="post", zorder=0)
    p2.set_ylabel("noise volatility multiplier", color="0.5")
    p.set_zorder(p2.get_zorder() + 1)
    p.patch.set_visible(False)
    p.set(title="(f) drifting stream: coverage over a 500-step window", xlabel="t", ylabel="rolling coverage",
          ylim=(0.4, 1.02))
    p.legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_all(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    q = args.quick
    t0 = time.time()
    res = {"alpha": args.alpha}
    if args.only and (out / "results.json").exists():  # re-run some stages, keep the others
        res = json.loads((out / "results.json").read_text())
    stages = [
        ("regression", lambda: E.regression_benchmark(range(2) if q else range(10), n_train=600 if q else 4000,
                                                       n_cal=300 if q else 2000, n_test=2000 if q else 20000,
                                                       alpha=args.alpha, max_iter=40 if q else 300)),
        ("coverage_distribution", lambda: E.coverage_distribution((20, 100) if q else (20, 100, 500, 2500),
                                                                  trials=50 if q else 1000, alpha=args.alpha,
                                                                  n_pool=3000 if q else 20000,
                                                                  n_eval=2000 if q else 200000,
                                                                  max_iter=40 if q else 300)),
        ("small_data", lambda: E.small_data((60,) if q else (100, 200, 500, 1000), trials=2 if q else 30,
                                            alpha=args.alpha, jackknife_max_n=60 if q else 200,
                                            n_test=1000 if q else 5000)),
        ("covariate_shift", lambda: E.covariate_shift((0.0, 1.0) if q else (0.0, 0.5, 1.0, 1.5, 2.0),
                                                      range(1) if q else range(10), n_train=600 if q else 4000,
                                                      n_cal=300 if q else 2000, n_test=2000 if q else 10000,
                                                      n_unlabeled=500 if q else 5000, alpha=args.alpha,
                                                      max_iter=40 if q else 300)),
        ("classification", lambda: E.classification(range(1) if q else range(5), n_train=2000 if q else 20000,
                                                    n_cal=1000 if q else 5000, n_test=2000 if q else 20000,
                                                    alpha=args.alpha, hidden=(32,) if q else (128, 128),
                                                    max_iter=20 if q else 60)),
        ("online", lambda: E.online(range(1) if q else range(5), T=3000 if q else 30000, n_train=500 if q else 2000,
                                    alpha=args.alpha, window=200 if q else 500, max_iter=40 if q else 300)),
    ]
    for name, fn in stages:
        if args.only and name not in args.only:
            continue
        print(f"== {name}", flush=True)
        t = time.time()
        res[name] = fn()
        res[name]["seconds"] = time.time() - t
        (out / "results.json").write_text(json.dumps(res, indent=1))
    res["total_seconds"] = sum(v["seconds"] for v in res.values() if isinstance(v, dict) and "seconds" in v)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    names = [n for n, _ in stages]
    if not args.no_plot and all(n in res for n in names):
        _plot(res, out / "benchmark.png")
    print(f"done in {res['total_seconds']:.0f}s -> {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cuq", description="Conformal prediction benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("all", help="run every experiment")
    a.add_argument("--out", default="cuq_out")
    a.add_argument("--alpha", type=float, default=0.1)
    a.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    a.add_argument("--no-plot", action="store_true")
    a.add_argument("--only", nargs="*", help="run only these stages")
    args = ap.parse_args(argv)
    return cmd_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
