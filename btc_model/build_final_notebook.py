"""Build (and optionally execute) notebook.ipynb at the repo root -- end-to-end reproduction of the final model segment_A (A3).

    python btc_model/build_final_notebook.py             # build only
    python btc_model/build_final_notebook.py --execute   # build and execute (about 1 hour on 4 cores), save with outputs
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# BTC 15-minute log-return forecasting -- final model segment_A (A3), end to end

**Task**: predict $Target_t = \ln(Close_{t+1}/Close_t)$ for each of the 2,881 15-minute bars in `test.csv`; the metric is the Pearson correlation $\rho$.

This notebook runs the whole pipeline **from scratch**. Its only inputs are `train.csv.zip` (or a plain `train.csv`), `test.csv` and `sample_submission.csv`; it writes `submission.csv` and `model.pkl`. Every step is implemented in `btc_model/final_pipeline.py` (feature code in `btc_model/features.py` and `btc_model/es_vn.py`, model training in `btc_model/fresh_cv.py`).

```
OHLCV (train + test concatenated in time order) --> 156 causal features + sigma --> leakage audit (source scan + 15 future-tampering tests)
  --> 24 validation folds of 30 days + the test fold; each fold trains on data up to 1 hour before it starts
  --> A3: lgb_esvn, cat_full, cat_esvn (3 seeds each) --> predictions in z-space (return / sigma)
  --> causal normalisation (divide by the previous window's std) --> equal-weight blend
  --> x min(Parkinson sigma, 2 x 30-day median)^3 --> x weekend weight (walk-forward)
  --> submission.csv (2,881 rows) + model.pkl
```

**How the model was built**: step by step on training-period cross-validation only -- freshness-aligned 30-day folds, volatility scaling of the predictions, selection of the 3-model ensemble, volatility-capped post-processing, walk-forward weekend weights, and finally a strictly causal version of every step. Each step was kept only because it improved the selection score (mean - std of fold Pearson on folds 0-17) and held up on the later confirmation folds 18-23 (table at the end).

**Leakage rules**: features at time $t$ use only bars at $t$ or earlier (backward-looking `rolling` / `ewm` / positive `shift` only; no `shift(-k)`, `center=True`, `bfill`, global scalers or external data). `test.csv` is used only for its OHLCV inputs, never to compute test-period returns or scores.

Run time: about 1 hour on 4 CPU cores (most of it is training 25 folds x 3 models x 3 seeds).
""")

code(r"""
import os, sys, time, random
sys.path.insert(0, os.path.abspath("."))
import numpy as np, pandas as pd, joblib
SEED = 42
random.seed(SEED); np.random.seed(SEED)            # model seeds are fixed to 0, 1, 2 in btc_model/fresh_cv.py
import btc_model.final_pipeline as P
from IPython.display import Markdown, display
pd.set_option("display.width", 200)
import lightgbm, catboost, sklearn, hmmlearn, scipy
print("versions:", {m.__name__: m.__version__ for m in [np, pd, lightgbm, catboost, sklearn, hmmlearn, scipy]})
T0 = time.time()
""")

md(r"""
## 1. Data and features

Unzip `train.csv.zip`, concatenate it with `test.csv` in time order (so the first test bars have a full look-back window), and compute 156 features. Every feature uses only the current bar and earlier bars.

| Family | Count | Content and rationale |
|---|---|---|
| Base | 87 | Multi-horizon and lagged returns (momentum / short-term reversal), realised and Parkinson volatility (volatility clustering), candle shape (close position, shadows, body: intrabar order flow), volume and Amihud illiquidity, moving-average deviation, EMA/MACD, RSI, Bollinger bands, distance to recent highs/lows, autocorrelation / skewness / kurtosis, calendar encodings |
| Multi-timeframe (MTF) | 27 | Returns, volatility, RSI, range and volume of *completed* 1h / 4h / 1d bars: slower context the 15-minute bars cannot see |
| HMM regime | 4 | Causal forward-filtered probabilities of a 3-state Gaussian HMM (fitted on 2018-01 -> 2024-01 only, before every validation period): low / medium / high volatility regime |
| Exponential smoothing (ES) | 24 | EWM smoothing of 8 noisy single-bar features (half-lives 1 hour / 4 hours / 1 day) to raise their signal-to-noise ratio |
| Volatility-normalised (VN) | 14 | Multi-horizon returns, MA deviations and EMA crossovers divided by sigma x sqrt(w), so they are comparable across calm and volatile regimes |

The definition of every feature is listed in `docs/features_en.md`.
""")

code(r"""
P.prepare_data()
d, sets = P.build_features()
print({k: len(v) for k, v in sets.items()})
""")

md(r"""
## 2. Leakage audit

- **Static source scan**: after stripping comments and strings, the feature code must not contain `shift(-k)`, `diff(-k)`, `center=True`, `bfill`, global scalers and similar patterns. The scan still reports `.fit()` (the HMM fit on training data before 2024-01, whose parameters are then frozen) and `fillna(0.0)` (a constant fill of the HMM inputs during warm-up); neither uses future information.
- **Future-tampering test**: at 5 cut points (last train bar, first test bar, mid-test, start of the second half of test, 50th bar from the end), replace all later OHLCV with NaN / random noise / nothing (truncate), recompute every feature, and require every earlier row and column to be **bit-identical**.
- **Determinism**: train the same model twice on the same data with the same seed and compare the predictions.
""")

code(r"""
audit = P.leakage_audit(d, sets)
t = audit["tamper"]
display(t)
assert len(t) == 15 and (t.mismatched_cols == 0).all() and t.identical.all() and t.sensitive.all()
assert "es_vn.py: found bfill" not in audit["static"] and audit["max_diff"] <= 1e-12
print("Leakage audit passed: all 15 tampering tests have mismatched_cols == 0")
""")

md(r"""
## 3. Training: 24 validation folds of 30 days + the test fold (about 1 hour)

The test period is 30 days and the final model is trained up to the start of the test period, so validation mimics this exactly: each 30-day fold trains on data up to 1 hour before the fold starts (freshness-aligned walk-forward validation). Training starts in 2018; samples are weighted by age (exponential decay, half-life 365 days) because recent market behaviour is more relevant.

| Model | Algorithm | Features | Target | Main hyperparameters | Seeds |
|---|---|---|---|---|---|
| `lgb_esvn` | LightGBM | base + ES/VN = 125 | `Target / sigma` (clipped to +-10) | Huber loss, lr 0.03, 31 leaves, 200 rounds, min_data_in_leaf 500, feature_fraction 0.7, bagging 0.7, L2 10 | 0, 1, 2 |
| `cat_full` | CatBoost | base + MTF + HMM = 118 | raw `Target` | Huber loss, lr 0.05, depth 6, 400 rounds, L2 10 | 0, 1, 2 |
| `cat_esvn` | CatBoost | all 156 | `Target / sigma` | same as `cat_full` | 0, 1, 2 |

The targets are divided by their own standard deviation before training, so Huber delta = 1 means one standard deviation (robust to extreme returns). Gradient-boosted trees were chosen because they handle 156 heterogeneous, non-linearly interacting features without scaling; the three members differ in algorithm, feature set and target, which makes their errors less correlated.

**Why these three models**: out of 5 candidate models (the three above plus `cat_base` and `ridge_esvn`), every combination x sigma power was scored by mean - std of fold Pearson on folds 0-17; this trio (A3) ranked first.
""")

code(r"""
P.train_folds(d, sets)
print(f"training done, {(time.time() - T0) / 60:.1f} minutes elapsed")
""")

md(r"""
## 4. Post-processing and validation results

The configuration was selected on folds 0-17 during development and then locked (`results/postproc_selected.json`, `results/segment_selected.json`); nothing is searched here.

1. Each model's z-prediction is divided by the standard deviation of its predictions in the **previous** window (causal; the first window uses its own). The three models are averaged with equal weights, then normalised the same way again.
2. Multiply by `min(Parkinson sigma, 2 x trailing 30-day median)^3`. The absolute predictable return is larger in volatile periods, and Pearson rewards putting the prediction magnitude there; the cap stops a few extreme periods from taking all the weight.
3. Weekend weight (walk-forward): fold k estimates "weekend Pearson / overall Pearson" from folds 0..k-1 only and uses `w = clip(1 + (r - 1), 0.5, 2)`; the first 6 folds use 1, the test fold uses all 24 folds.

Folds 6-17 are the selection set and folds 18-23 the confirmation set (never used for any choice).

**Why stability over the highest average**: several variants had a higher mean on the selection folds, but they owed it to a few very strong folds and had a larger spread. Every choice was therefore ranked by *mean - std* of fold Pearson instead of the mean: the 30-day test period is a single draw, and a stable model is more likely to stay positive in an unknown regime. Example from the post-processing step (`results/postproc.md`):

| Variant | Folds 0-17 mean | Std | Mean - std | Folds 18-23 mean | Positive folds 18-23 |
|---|---|---|---|---|---|
| no volatility cap | **+0.0623** | 0.0281 | +0.0342 | +0.0254 | 4/6 |
| **cap at 2 x 30-day median (adopted)** | +0.0590 | 0.0229 | **+0.0361** | **+0.0267** | **5/6** |

On the six later confirmation folds, which were never used for any choice, the capped version also did better -- consistent with the market regime shifting in the most recent months, and with the recency weighting used in training (half-life 365 days).
""")

code(r"""
res = P.postprocess()
display(Markdown(P.cv_report(res, audit)))
""")

code(r"""
import matplotlib.pyplot as plt
s = res["rho"][P.FINAL]
colors = ["#9c9c9c"] * 6 + ["#257de0"] * 12 + ["#f47230"] * 6
fig, ax = plt.subplots(figsize=(10, 3.4), dpi=110)
ax.bar(s.index, s.values, color=colors, width=0.7)
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("fold (grey: warm-up, blue: selection, orange: confirmation)"); ax.set_ylabel("Pearson")
ax.set_title("segment_A: per-fold Pearson (final pipeline)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Deliverables: submission.csv and model.pkl

The test-fold models (trained on all data up to the start of the test period) predict the 2,881 test bars; the same locked post-processing is applied. The predictions are rescaled by a constant taken from fold 23 (this does not change Pearson).
""")

code(r"""
sub = P.write_deliverables(res, d)
sample = pd.read_csv("sample_submission.csv")
checks = {
    "2,881 rows": len(sub) == 2881,
    "columns match sample": list(sub.columns) == list(sample.columns),
    "timestamps match sample": bool((sub.Timestamp == sample.Timestamp).all()),
    "no NaN / Inf": bool(np.isfinite(sub.Prediction).all()),
    "std > 0": bool(sub.Prediction.std() > 0),
}
display(pd.Series(checks, name="passed")); assert all(checks.values())
bundle = joblib.load("model.pkl")
print("model.pkl:", list(bundle), "| test-fold models:", {m: len(v["models"]) for m, v in bundle["models"].items()})
print(f"total run time {(time.time() - T0) / 60:.1f} minutes")
""")

md(r"""
## Appendix: iteration path (training-period cross-validation only)

Each step was kept only because it improved the selection score (mean - std of fold Pearson on folds 0-17) and held up on the confirmation folds 18-23. Steps 2-5 come from the development records (`results/fresh_cv.md`, `results/postproc.md`, `results/segment_weight.md`), measured before the final causal-normalisation fix, so their absolute values differ slightly from the results in section 4.

| Step | Change | Evidence |
|---|---|---|
| 1 | **Freshness-aligned validation**: train each fold up to its start, 30-day folds | Models trained 30 / 60 days earlier lose 0.0004-0.0040 Pearson, so validation must match the test set-up (train until now, predict 30 days) |
| 2 | **Volatility scaling of predictions** (x sigma^p) | Every model improves monotonically with p, e.g. `cat_full` mean over 24 folds +0.0387 (p = 0) -> +0.0516 (p = 2) |
| 3 | **Ensemble selection**: all subsets of 5 candidate models | `lgb_esvn + cat_full + cat_esvn` (A3) ranks first: selection mean - std +0.0333 |
| 4 | **Post-processing**: Parkinson sigma, cap at 2 x 30-day median, power 3 | Selection mean - std +0.0329 -> +0.0361; confirmation mean +0.0256 -> +0.0267 |
| 5 | **Walk-forward weekend weight** (lambda = 1) | Selection mean - std +0.0391 -> +0.0410 (better in 9/12 folds); confirmation mean +0.0267 -> +0.0289 |
| 6 | **Strictly causal pipeline**: normalise by the previous window's std; remove `bfill` from the sigma warm-up | Results in section 4 |
""")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
