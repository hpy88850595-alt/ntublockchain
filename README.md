# SC6117 Crypto Forecasting — final model segment_A (A3)

Modelling code, results and submission for the Kaggle course competition *SC6117 Assignment: Crypto Forecasting*. **The final model is segment_A (A3)** (`btc_model/`).

---

## 1. Task

- **Data**: BTC 15-minute bars (OHLCV). Training set `train.csv.zip` (2012-01-01 -> 2026-10-16 03:00), test set `test.csv` (2026-10-16 03:15 -> 2026-11-15 03:15, 2,881 bars).
- **Target**: `Target(t) = log(Close[t+1] / Close[t])`, the log return of the next 15-minute bar.
- **Metric**: Pearson correlation between predictions and targets.

## 2. Deliverables and how to reproduce

| File | Content |
|---|---|
| [`notebook.ipynb`](notebook.ipynb) | **End-to-end reproduction** from `train.csv.zip` / `test.csv`: features -> leakage audit -> training -> post-processing -> submission (executed, with outputs) |
| `notebook.html` | HTML export of the notebook (all outputs included) |
| `submission.csv` | Final predictions (2,881 rows, `Timestamp,Prediction`, no NaN / Inf) |
| `model.pkl` | All test-fold models (3 models x 3 seeds), HMM parameters, normalisation constants, sigma scaling and weekend weights |
| `README.pdf` | PDF version of this README (built by `python btc_model/make_submission_zip.py`, which also packs `<Matric>.zip`) |
| [`results/segment_A_final_cv.md`](results/segment_A_final_cv.md) | segment_A on the 24 x 30-day validation folds, with the leakage audit |

```bash
# 1. Install dependencies (tested on Python 3.13)
pip install -r requirements.txt          # to open the notebook also: pip install notebook

# 2a. Open notebook.ipynb in Jupyter and run all cells (about 1 hour on 4 CPU cores)
# 2b. Or run the whole pipeline from the command line; it writes submission.csv and model.pkl
python -m btc_model.final_pipeline
```

The pipeline uses training-period labels only. `test.csv` is used only to build test-period features from its OHLCV, never to compute any test-period return or score. Intermediate files go to `outputs/` (git-ignored). If only a plain `train.csv` is available (instead of `train.csv.zip`), put it in the repository root.

## 3. Approach summary

```
OHLCV (train + test concatenated in time order) --> 156 causal features + sigma --> 3 gradient-boosting models (3 seeds each) --> z-space predictions
      --> causal normalisation (divide by the previous window's std), equal-weight blend --> x min(Parkinson sigma, 2 x 30-day median)^3 --> x weekend weight --> submission
```

1. **Causal features.** Train and test are concatenated in time order so the first test bars have a full look-back window; every feature is built with backward-looking `rolling` / `ewm` / positive `shift` only. Raw prices are never used as features (they are non-stationary); everything is a return, ratio, z-score or probability.
2. **Volatility-aware targets.** 15-minute returns are dominated by volatility regimes. Two of the three models learn `Target / sigma` (the return in units of current volatility), which makes the target closer to stationary and lets the trees focus on direction.
3. **Diverse gradient-boosted ensemble.** LightGBM and CatBoost with different feature sets and targets; each averaged over 3 seeds. Errors of the members are only partly correlated, so the equal-weight blend is more stable than any single model.
4. **Post-processing aligned with the metric.** Pearson rewards putting large predictions where returns are large. The blended z-score is therefore multiplied by capped volatility cubed and by a walk-forward weekend weight.
5. **Freshness-aligned validation.** The model is trained up to the start of the 30-day test period, so validation uses 24 folds of 30 days, each trained up to 1 hour before the fold. All choices were made on folds 0-17; folds 18-23 are a confirmation set.

## 4. Features (156, all using only the current and earlier bars)

| Family | Count | Content | Rationale |
|---|---|---|---|
| Base | 87 | Multi-horizon and lagged returns, realised / Parkinson volatility, candle shape (close position, shadows, body), volume and Amihud illiquidity, moving-average deviation, EMA / MACD, RSI, Bollinger bands, distance to recent highs / lows, autocorrelation / skewness / kurtosis, calendar encodings | Momentum and short-term reversal, volatility clustering, intrabar order flow, liquidity, intraday / weekly seasonality |
| Multi-timeframe (MTF) | 27 | Returns, volatility, RSI, range and volume of *completed* 1h / 4h / 1d bars | Slower context that single 15-minute bars cannot see |
| HMM regime | 4 | Causal forward-filtered probabilities of a 3-state Gaussian HMM (fitted on 2018-01 -> 2024-01 only, before every validation period) | Lets the trees condition on the volatility regime |
| Exponential smoothing (ES) | 24 | EWM smoothing of 8 noisy single-bar features (half-lives 1 hour / 4 hours / 1 day) | Raises the signal-to-noise ratio of very noisy inputs |
| Volatility-normalised (VN) | 14 | Multi-horizon returns, MA deviations and EMA crossovers divided by sigma x sqrt(w) | Makes trend features comparable across calm and volatile regimes |

The definition, model usage and importance of every feature are listed in [`docs/features_en.md`](docs/features_en.md).

## 5. Models

| Model | Algorithm | Features | Training target | Main hyperparameters |
|---|---|---|---|---|
| `lgb_esvn` | LightGBM | base + ES + VN (125) | volatility-normalised `Target / sigma` (clipped to +-10) | Huber loss, lr 0.03, 200 rounds, 31 leaves, min_data_in_leaf 500, feature_fraction 0.7, bagging_fraction 0.7, lambda_l2 10 |
| `cat_full` | CatBoost | base + MTF + HMM (118) | raw `Target` | Huber loss, lr 0.05, 400 rounds, depth 6, l2_leaf_reg 10 |
| `cat_esvn` | CatBoost | all (156) | volatility-normalised `Target / sigma` (clipped to +-10) | same as `cat_full` |

- **Training process**: training data start in 2018 (2017 is used only to warm up the features). Each model is trained with 3 random seeds (0, 1, 2) and the predictions averaged. Sample weights decay with age (half-life 365 days), because recent market behaviour is more relevant. Targets are divided by their own std before training, so the Huber delta = 1 corresponds to one standard deviation (robust to extreme returns).
- **sigma**: square root of the EWM (half-life 1 day) of squared 15-minute returns.
- **Why these three models**: out of 5 candidate models (the three above plus `cat_base` and `ridge_esvn`), every combination x sigma power was scored by "mean - std of fold Pearson" on folds 0-17; A3 was the best. Gradient-boosted trees handle 156 heterogeneous, interacting features without scaling and are robust to noisy inputs with strong regularisation (large leaves, L2, Huber loss).

## 6. Post-processing (all causal)

1. **z-space**: every model's prediction is expressed as "predicted return / sigma".
2. **Causal normalisation + equal-weight blend**: in window k, each model's prediction is divided by the std of its predictions in the **previous** window; the three models are averaged with equal weights and normalised the same way again (uses past predictions only, never labels).
3. **sigma scaling**: multiply by `sigma_eff^3`, `sigma_eff = min(Parkinson sigma, 2 x trailing 30-day median of sigma)`. Predictability is higher in volatile periods, and Pearson rewards putting the prediction magnitude there; the cap stops extreme periods from taking all the weight.
4. **Weekend weight**: estimated walk-forward (fold k uses only the out-of-sample results of earlier folds; lambda = 1, clipped to [0.5, 2]); the test period uses all 24 folds.

The post-processing configuration was selected on validation folds during development and then locked (`results/postproc_selected.json`, `results/segment_selected.json`).

## 7. Validation

- **Freshness-aligned walk-forward validation**: the 720 days before the test period are split into 24 folds of 30 days; each fold's models are trained only on data up to 1 hour before the fold starts (matching "train up to the test start, predict 30 days").
- **Selection vs confirmation**: every design choice was made on folds 0-17 only (weekend weights on folds 6-17) by "mean - std of fold Pearson"; folds 18-23 are reported only.
- **Why stability over the highest average**: several variants had a higher mean on the selection folds than the final configuration, but they owed it to a few very strong folds and had a larger spread. Every choice was therefore ranked by *mean - std* of fold Pearson instead of the mean: the 30-day test period is a single draw, and a stable model is more likely to stay positive in an unknown regime than one that wins on average through a few strong folds. Example from the post-processing step (`results/postproc.md`):

  | Variant | Folds 0-17 mean | Std | Mean - std | Folds 18-23 mean | Positive folds 18-23 |
  |---|---|---|---|---|---|
  | no volatility cap | **+0.0623** | 0.0281 | +0.0342 | +0.0254 | 4/6 |
  | **cap at 2 x 30-day median (adopted)** | +0.0590 | 0.0229 | **+0.0361** | **+0.0267** | **5/6** |

  On the six later confirmation folds, which were never used for any choice, the capped version also did better. This is consistent with the market regime shifting in the most recent months, and with the recency weighting used in training (half-life 365 days).

## 8. Leakage audit (`notebook.ipynb`, section 2)

- **Future-tampering test**: at 5 cut points (last train bar, first test bar, mid-test, start of the second half of test, 50th bar from the end) all later OHLCV is replaced by NaN / random noise / nothing (truncation), and all 156 features are recomputed. Every earlier row and column stays bit-identical: all 15 tests have `mismatched_cols == 0`.
- **Source scan**: no `shift(-k)`, `diff(-k)`, `center=True`, `bfill` and the like. The `.fit()` still reported is the HMM fit on training data before 2024-01 (parameters frozen afterwards); `fillna(0.0)` is a constant fill of the HMM inputs during warm-up.
- **Determinism**: training twice with the same data and seed gives a max absolute difference < 1e-12 (floating-point summation order in multi-threaded LightGBM).
- Two changes were made to the original development version to make it strictly causal: the `bfill()` in the sigma warm-up was replaced by a fixed floor (values from 2018 on are unchanged), and window normalisation now divides by the *previous* window's std instead of the window's own std.

## 9. Iteration path (training-period cross-validation only)

The model was built step by step; each step was kept only because it improved the selection score (mean − std of fold Pearson on folds 0-17) and held up on the confirmation folds 18-23. Steps 2-5 come from the development records (`results/fresh_cv.md`, `results/postproc.md`, `results/segment_weight.md`), measured before the final causal-normalisation fix, so their absolute values differ slightly from the final table below.

| Step | Change | Evidence |
|---|---|---|
| 1 | **Freshness-aligned validation**: train each fold up to its start, 30-day folds | Models trained 30 / 60 days earlier lose 0.0004-0.0040 Pearson, so validation must match the test set-up (train until now, predict 30 days) |
| 2 | **Volatility scaling of predictions** (x sigma^p) | Every model improves monotonically with p, e.g. `cat_full` mean over 24 folds +0.0387 (p = 0) -> +0.0516 (p = 2) |
| 3 | **Ensemble selection**: all subsets of 5 candidate models | `lgb_esvn + cat_full + cat_esvn` (A3) ranks first: selection mean - std +0.0333 |
| 4 | **Post-processing**: Parkinson sigma, cap at 2 x 30-day median, power 3 | Selection mean - std +0.0329 -> +0.0361; confirmation mean +0.0256 -> +0.0267 |
| 5 | **Walk-forward weekend weight** (lambda = 1) | Selection mean - std +0.0391 -> +0.0410 (better in 9/12 folds); confirmation mean +0.0267 -> +0.0289 |
| 6 | **Strictly causal pipeline**: normalise by the previous window's std; remove `bfill` from the sigma warm-up | Final numbers below (essentially unchanged) |

### Final model on the 24 x 30-day validation folds ([`results/segment_A_final_cv.md`](results/segment_A_final_cv.md))

| Stage | Folds 6-17 mean | Std | Mean - std | Folds 18-23 mean | All 24 folds mean | Positive folds |
|---|---|---|---|---|---|---|
| z-space (equal-weight blend) | +0.0449 | 0.0195 | +0.0254 | +0.0172 | +0.0365 | 24/24 |
| x sigma_eff^3 | +0.0576 | 0.0183 | +0.0393 | +0.0262 | +0.0509 | 23/24 |
| **final (+ weekend weights)** | **+0.0587** | 0.0174 | **+0.0414** | **+0.0286** | +0.0521 | 23/24 |

Weekend weights used for the test fold: weekend x1.78, weekday x0.89. Pearson on folds 18-23 (the last 6 months) is about half of the earlier level, a sign that the market regime is changing.

## 10. Repository layout

```
.
├── notebook.ipynb / notebook.html   # final pipeline segment_A, end to end (executed, with outputs)
├── submission.csv / model.pkl / README.pdf
├── btc_model/               # segment_A
│   ├── final_pipeline.py    # end-to-end pipeline (called step by step by the notebook)
│   ├── build_final_notebook.py  # builds / executes notebook.ipynb
│   ├── features.py          # base 87 + multi-timeframe 27 + HMM 4 features
│   ├── es_vn.py             # exponential smoothing 24 + volatility-normalised 14 features, sigma
│   ├── fresh_cv.py          # 24 x 30-day freshness-aligned validation, trains each fold's models
│   ├── postproc.py          # sigma table, causal normalisation; post-processing grid (development)
│   ├── segment_weight.py    # segment reliability weighting grid (development, chose the weekend dimension)
│   ├── check_leakage.py     # truncation leakage check
│   ├── importance.py / perm_importance.py / perm_report.py          # feature importance
│   ├── factor_doc.py        # feature documentation (docs/features_en.md, docs/segment_A_模型与因子说明.md)
│   └── make_submission_zip.py   # builds README.pdf and notebook.html, packs <Matric>.zip
├── gemini_idea/             # leakage self-tests (leakage.py) used by the notebook
├── docs/                    # feature documentation
├── results/                 # tables, figures and locked configurations of every experiment
├── train.csv.zip / test.csv / sample_submission.csv
└── requirements.txt
```

## 11. Main result files

| File | Content |
|---|---|
| [`results/segment_A_final_cv.md`](results/segment_A_final_cv.md) | final segment_A pipeline on the 24 validation folds |
| [`results/feature_importance.png`](results/feature_importance.png) | training split-gain importance of the 156 features |
| [`results/perm_importance.md`](results/perm_importance.md) | permutation importance (single features and feature groups) |
| [`results/fresh_cv.md`](results/fresh_cv.md) / [`results/postproc.md`](results/postproc.md) / [`results/segment_weight.md`](results/segment_weight.md) | iteration records (steps 1-5): single models x sigma power and ensemble selection, post-processing grid, weekend weighting |

Some development records under `results/` and `docs/segment_A_模型与因子说明.md` were written in Chinese during development; this README and `docs/features_en.md` are the English reference.
