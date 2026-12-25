<p align="center"><img src="docs/banner.svg" width="100%" alt="Conformal Prediction: Intervals that keep their promise, checked exactly"></p>

# conformal-uq: conformal prediction, scored by exact conditional coverage

[![tests](https://github.com/mmd607/conformal-uq/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/conformal-uq/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[Regression](#1-regression-marginal-coverage-is-easy-conditional-coverage-is-not) · [The coverage guarantee](#2-the-coverage-guarantee-is-a-beta-law-and-it-holds-exactly) · [Small data](#3-small-data-cv-and-jackknife-beat-splitting) · [Covariate shift](#4-covariate-shift-weights-restore-the-guarantee) · [Classification](#5-classification-same-coverage-very-different-sets) · [Drifting streams](#6-drifting-streams-aci-holds-the-rate) · [Honest caveats](#honest-caveats) · [Usage](#usage)

> **In short:** on data like the calibration data, every conformal method reaches the promised 90% on average, but split conformal covers only 60% of the hardest inputs. Adaptive scores raise that to 84–87%, and none reaches the oracle.

Conformal prediction turns any model into one that outputs **intervals or sets with a guaranteed coverage rate**, such as "90% of the time the true value is inside", with no assumptions beyond exchangeable data. The guarantee is **marginal** (on average over inputs), and most benchmarks can only check that average on a held-out sample.

This project uses synthetic tasks where **p(y | x) is known exactly**. That allows every method to be scored on its *exact* conditional coverage P(y ∈ C(x) | x) at every test point, with no sampling noise, and compared with an oracle that knows the truth. Every method is implemented from scratch on top of scikit-learn models:

| | Methods |
|---|---|
| **Regression** | split conformal (absolute residual), normalised / locally-weighted conformal, **conformalised quantile regression (CQR)**, **CV+** and **jackknife+**; uncalibrated baselines: raw quantile regression, homoscedastic Gaussian band |
| **Covariate shift** | **weighted conformal prediction** (Tibshirani et al. 2019) with the true density ratio and with one estimated by a classifier |
| **Classification** | **LAC** (threshold), randomised **APS**, **RAPS** (tuned rank penalty), **Mondrian** (class-conditional) LAC; baseline: "trust the softmax"; oracle sets built from the true probabilities |
| **Non-exchangeable streams** | static and rolling-window conformal, **adaptive conformal inference (ACI)** (Gibbs & Candès 2021), and an aggregated multi-γ ACI |

**Tasks.** Regression: y = f(x) + σ(x)·ε in 8-d, with noise scale σ(x) = 0.1 + 0.7|x₀| (strongly heteroscedastic) and **right-skewed** ε (standardised Gamma(2)), so the best interval is both wider in places and asymmetric. Classification: 10 classes, nonlinear logits multiplied by (0.4 + 1.6|x₀|), so difficulty varies a lot across inputs (Bayes accuracy 0.656). Stream: volatility jumps between regimes (×0.5 to ×3.5) plus a slow drift in the mean.

All results use α = 0.1 (target 90%). They are averaged over 10 seeds (regression, shift), 5 seeds (classification, stream), 30 trials (small data) or 1,000 trials (Beta law).

![Benchmark](docs/benchmark.png)

## 1. Regression: marginal coverage is easy, conditional coverage is not

n_train = 4,000, n_cal = 2,000, 20,000 test points, gradient-boosted trees as base models:

| Method | Coverage | Mean width | Width / oracle | Worst |x₀|-decile coverage | Mean |cov(x) − 0.9| |
|---|---|---|---|---|---|
| Gaussian band (not conformal) | 0.915 | 2.86 | 1.40 | 0.647 | 0.098 |
| raw quantile regression (not conformal) | **0.775** | 2.06 | 1.01 | 0.714 | 0.154 |
| split conformal | 0.898 | 2.61 | 1.28 | **0.603** | 0.105 |
| normalised conformal | 0.897 | 2.59 | 1.27 | **0.873** | **0.084** |
| **CQR** | 0.895 | 2.60 | 1.27 | 0.840 | 0.087 |
| oracle (true conditional quantiles) | 0.900 | 2.05 | 1.00 | 0.900 | 0 |

- **Quantile regression alone under-covers badly (77.5% instead of 90%).** Tree quantile models fit on finite data are overconfident. The conformal step in CQR moves the same models to 89.5%.
- **All conformal methods hit 90% on average, but split conformal does it by over-covering easy points (99%) and under-covering hard ones (60%).** Its intervals have constant width while the noise does not. Normalised conformal and CQR adapt the width to the input and lift the worst decile to 84–87%. None reaches the oracle's flat 90%: conditional coverage is impossible to guarantee in general, and adaptive scores only approximate it.
- **Average width barely separates the methods (2.59–2.61); conditional coverage does.** A benchmark that reports only coverage and width would call them equivalent.
- The gap to the oracle width (≈ 27%) is the cost of estimating f and σ from 4,000 points.

## 2. The coverage guarantee is a Beta law, and it holds exactly

Coverage *conditional on the calibration set* is a random variable: Beta(k, n + 1 − k) with k = ⌈(n + 1)(1 − α)⌉. 1,000 fresh calibration sets were drawn at each n, and the exact coverage of each was computed:

| n_cal | Mean coverage (theory) | Std (theory) | 5th percentile (theory) | KS test vs Beta, p |
|---|---|---|---|---|
| 20 | 0.9075 (0.9048) | 0.0635 (0.0626) | 0.779 (0.784) | 0.06 |
| 100 | 0.9002 (0.9010) | 0.0299 (0.0296) | 0.845 (0.848) | 0.39 |
| 500 | 0.9002 (0.9002) | 0.0137 (0.0134) | 0.878 (0.877) | 0.52 |
| 2500 | 0.9004 (0.9000) | 0.0060 (0.0060) | 0.890 (0.890) | 0.24 |

**The empirical distribution matches the theory at every sample size.** The practical message is in the std column. With 100 calibration points, 1 deployment in 20 will have coverage below 84.5%, even though the "guarantee" is 90%. Choose n_cal from the Beta quantile you can tolerate, not from the mean.

## 3. Small data: CV+ and jackknife+ beat splitting

When data is scarce, holding out half for calibration is expensive. CV+ (10 folds) and jackknife+ use every point for both training and calibration:

| n (total) | split: coverage / width | CV+ (K=10): coverage / width | jackknife+: coverage / width |
|---|---|---|---|
| 100 | 0.899 / 5.00 | 0.903 / 4.48 | 0.899 / 4.40 |
| 200 | 0.902 / 4.47 | 0.908 / 4.08 | 0.900 / 3.94 |
| 500 | 0.898 / 3.75 | 0.908 / 3.39 | – |
| 1000 | 0.898 / 3.32 | 0.910 / 3.14 | – |

**CV+ gives 9–10% narrower intervals at every n and still covers, slightly conservatively (90.3–91%).** The worst-case guarantee is only 1 − 2α, but in practice it is close to 1 − α. Jackknife+ is narrower still, but it needs n model fits, so it was run only up to n = 200. Its coverage also varies less from trial to trial than split's (std 0.025 vs 0.033 at n = 100).

## 4. Covariate shift: weights restore the guarantee

The test distribution moves x₀ by `shift` (into the high-noise region); the calibration data does not move:

| shift | ESS of 2,000 calibration points | split | CQR | weighted split (true w) | weighted split (**estimated** w) | weighted CQR (est. w) |
|---|---|---|---|---|---|---|
| 0.0 | 2000 | 0.903 | 0.903 | 0.903 | 0.903 | 0.903 |
| 0.5 | 1555 | 0.883 | 0.894 | 0.904 | 0.903 | 0.903 |
| 1.0 | 726 | 0.826 | 0.874 | 0.909 | 0.907 | 0.908 |
| 1.5 | 223 | 0.741 | 0.845 | 0.922 | 0.920 | 0.912 |
| 2.0 | 67 | **0.643** | 0.809 | 0.934 | 0.934 | 0.928 |

- **Unweighted split conformal collapses to 64% coverage**; CQR degrades more gracefully (81%) because its intervals already widen where the noise is.
- **Weighted conformal keeps coverage ≥ 90% at every shift, and a logistic-regression estimate of the density ratio works as well as the true one.**
- The price is width and, at large shifts, **infinite intervals**. With an effective sample size of 67, 4.3% of test points get (−∞, ∞), because a single test point carries more weight than the 10% tail of the calibration set. This is the method being honest about having no information there. Weighted CQR is 12–22% narrower than weighted split.

## 5. Classification: same coverage, very different sets

A 2-layer MLP (accuracy 0.610, Bayes 0.656), 5,000 calibration points, 20,000 test points:

| Method | Coverage | Mean set size | Empty sets | Worst class coverage | Hardest-quintile coverage | SSCV |
|---|---|---|---|---|---|---|
| naive (softmax mass ≥ 0.9) | 0.914 | 3.05 | 0% | 0.769 | 0.833 | 0.044 |
| **LAC** | 0.900 | **2.80** | 0% | 0.725 | 0.787 | 0.034 |
| APS | 0.898 | 3.05 | 0.9% | 0.769 | **0.837** | **0.022** |
| RAPS | 0.901 | 3.05 | 0.6% | 0.761 | 0.816 | 0.035 |
| **Mondrian LAC** | 0.901 | 3.02 | 0% | **0.878** | 0.794 | 0.041 |
| oracle (true probabilities) | 0.899 | 2.80 | 1.8% | 0.781 | 0.897 | 0.029 |

(SSCV = size-stratified coverage violation: the largest |coverage − 0.9| over non-empty set sizes 1, 2, 3, ≥4.)

- **LAC gives the smallest sets, as small on average as the oracle, but it is the least conditional.** It under-covers the hardest inputs (79%) and the hardest class (72.5%).
- **APS trades 9% larger sets for better conditional behaviour**: the best hardest-quintile coverage and the lowest SSCV. RAPS's rank penalty is meant for many-class problems such as ImageNet; with 10 classes it adds nothing here.
- **Mondrian is the only method that fixes per-class coverage** (worst class 72.5% → 87.8%) at a cost of 8% in set size.
- The naive softmax rule happens to over-cover here (91.4%), mostly because it always includes the class that crosses the 90% mass (the MLP itself is over-confident: mean top probability 0.655 vs accuracy 0.610). It has no guarantee in either direction.
- Even the oracle's *class*-conditional coverage is 78%. Oracle sets are built to be input-conditional, which is a different property from class-conditional.

## 6. Drifting streams: ACI holds the rate

30,000 steps after a model is trained on the first 2,000; scores are |y_t − μ(x_t)|; 500-step windows:

| Method | Long-run coverage | Worst 500-step window | Windows < 85% | Median width | Infinite |
|---|---|---|---|---|---|
| static (calibrate once) | **0.739** | 0.424 | 61% | 3.59 | 0% |
| rolling window (last 500) | 0.896 | 0.754 | 10% | 5.01 | 0% |
| **ACI, γ = 0.005** | **0.900** | 0.836 | 0.9% | 5.20 | 0% |
| ACI, γ = 0.05 | 0.900 | **0.881** | **0%** | 5.10 | 2.2% |
| aggregated ACI (8 γ's) | 0.900 | 0.844 | 0.2% | 5.15 | 0% |

- **Calibrating once fails as soon as the volatility changes** (74% long-run, 42% in the worst window).
- A rolling window recovers the long-run rate but lags every regime change.
- **ACI hits 0.900 on every seed, as its deterministic bound promises** (|error rate − α| ≤ 0.006 for γ = 0.005 here). A larger γ reacts faster (no window below 85%) but sometimes asks for infinite intervals when it has been wrong several times in a row. Aggregating several γ's sits between the two without manual tuning.

## Honest caveats

- Synthetic tasks, by design: exact conditional coverage needs a known p(y | x). The qualitative findings (split conformal is not adaptive, LAC is not conditional, static calibration breaks under drift) are well documented on real data. The specific numbers are properties of these tasks.
- Base models are scikit-learn gradient-boosted trees and an MLP with fixed, untuned hyper-parameters. Better base models narrow every interval, but they do not change the coverage properties.
- "Worst decile / quintile" coverage is one way to summarise conditional coverage; the bins are along the input feature that drives the noise or difficulty, chosen with knowledge of the task.
- RAPS's λ and k_reg are tuned on 30% of the calibration set, which leaves fewer points for the quantile.
- Weighted conformal assumes the shift is purely in p(x); a shift in p(y | x) is not covered.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                          # 19 tests, ~30 s
cuq all --out outputs              # full benchmark, ~40 min on a laptop CPU (jackknife+ dominates)
cuq all --quick --out /tmp/q       # smoke test, ~20 s
cuq all --out outputs --only classification online   # re-run some stages, keep the rest
```

```python
from cuq.data import RegTask
from cuq.regression import CQR
import numpy as np

task, rng = RegTask(), np.random.default_rng(0)
X, y = task.sample(6000, rng)
model = CQR(alpha_fit=0.1).fit(X[:4000], y[:4000]).calibrate(X[4000:], y[4000:], alpha=0.1)
lo, hi = model.predict(task.sample_x(5, rng))
```

## Layout

```
src/cuq/
  data.py            tasks with known p(y|x): regression (exact conditional coverage), classification, drifting stream
  regression.py      conformal quantile, split / normalised / CQR / CV+ / jackknife+, weighted conformal
  classification.py  LAC, APS, RAPS, Mondrian, naive, oracle sets
  online.py          static, rolling, ACI, aggregated ACI; long-run bound
  experiments.py     the six experiments
  cli.py             runner and figure
tests/               19 tests, including: E[coverage] = k/(n+1) exactly, weighted = unweighted for equal weights,
                     weighting restores coverage under shift, APS score of the true label is Uniform(0,1) under
                     the true model, oracle sets have exact conditional coverage, ACI long-run bound holds
```

## References

- Vovk, Gammerman & Shafer (2005). *Algorithmic Learning in a Random World.*
- Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018). *Distribution-free predictive inference for regression.* JASA.
- Romano, Patterson & Candès (2019). *Conformalized quantile regression.* NeurIPS.
- Barber, Candès, Ramdas & Tibshirani (2021). *Predictive inference with the jackknife+.* Annals of Statistics.
- Tibshirani, Barber, Candès & Ramdas (2019). *Conformal prediction under covariate shift.* NeurIPS.
- Romano, Sesia & Candès (2020). *Classification with valid and adaptive coverage.* NeurIPS.
- Angelopoulos, Bates, Malik & Jordan (2021). *Uncertainty sets for image classifiers using conformal prediction.* ICLR.
- Gibbs & Candès (2021). *Adaptive conformal inference under distribution shift.* NeurIPS.
- Zaffran, Féron, Goude, Josse & Dieuleveut (2022). *Adaptive conformal predictions for time series.* ICML.
- Angelopoulos & Bates (2023). *Conformal prediction: a gentle introduction.* Foundations and Trends in ML.

## License

MIT
