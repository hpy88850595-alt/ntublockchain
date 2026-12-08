# SC6117 Crypto Forecasting — final model segment_A (A3)

**Task.** Predict `Target(t) = log(Close[t+1] / Close[t])` for the 2,881 BTC 15-minute bars in `test.csv` (2026-10-16 → 2026-11-15); metric: Pearson correlation. Training data: `train.csv.zip` (2012 → 2026-10-16).

**Reproduce.** `pip install -r requirements.txt`, then run all cells of `notebook.ipynb` (≈1 h on 4 CPU cores) or `python -m btc_model.final_pipeline`. Both write `submission.csv` and `model.pkl`. Seeds are fixed (global 42; model seeds 0, 1, 2).

## 1. Approach Summary

```
OHLCV (train + test in time order) → 156 causal features → 3 boosted-tree models × 3 seeds
  → causal normalisation + equal-weight blend → × capped volatility³ → × weekend weight → submission
```

1. **Causal features only.** Every feature at bar *t* uses bars ≤ *t* (backward `rolling` / `ewm` / positive `shift`). No raw prices (non-stationary); all features are returns, ratios, z-scores or probabilities. `test.csv` supplies OHLCV inputs only; its future returns are never computed.
2. **Volatility-aware target.** Two models learn `Target / σ` (return in units of current volatility, σ = EWM std, half-life 1 day), which is closer to stationary than the raw return.
3. **Diverse ensemble.** LightGBM + two CatBoost models with different feature sets and targets; errors are only partly correlated, so the blend is more stable than any member.
4. **Metric-aware post-processing.** Pearson rewards large predictions where returns are large, so the blended signal is scaled by capped volatility cubed and by a walk-forward weekend weight.
5. **Validation that mimics the test.** The test is 30 days after the end of training, so validation uses 24 folds of 30 days, each trained only on data up to 1 h before the fold. All choices were made on folds 0–17; folds 18–23 are a confirmation set.

## 2. Features Usage (156 features)

| Family | # | Content | Why |
|---|---|---|---|
| Base | 87 | Lagged and multi-horizon returns; realised / Parkinson volatility; candle shape (close position, shadows, body); volume, Amihud illiquidity; MA deviation, EMA/MACD, RSI, Bollinger; distance to recent high/low; autocorrelation, skew, kurtosis; hour / weekday encodings | Momentum & short-term reversal, volatility clustering, intrabar order flow, liquidity, seasonality |
| Multi-timeframe | 27 | Return, volatility, RSI, range, volume of *completed* 1h / 4h / 1d bars | Slower context invisible in 15-min bars |
| HMM regime | 4 | Forward-filtered probabilities of a 3-state Gaussian HMM, fitted on 2018–2024-01 only, then frozen | Lets trees condition on the volatility regime |
| Exp. smoothing (ES) | 24 | EWM (half-life 1h / 4h / 1d) of 8 noisy single-bar features | Raises signal-to-noise ratio |
| Vol-normalised (VN) | 14 | Multi-horizon returns, MA deviations, EMA crossovers ÷ σ√w | Comparable across calm and volatile regimes |

Most important features (split gain and permutation tests on the 24 folds): short lagged returns, multi-horizon returns, Parkinson volatility, candle-shape and volume features. The definition of every feature is in `docs/features_en.md`.

**Leakage audit** (notebook section 2). *Future-tampering test:* at 5 cut points (last train bar, first test bar, mid-test, second half, 50th-last bar) all later OHLCV is replaced by NaN / random noise / deleted, and all features are recomputed. In all 15 tests every earlier value is bit-identical (`mismatched_cols = 0`). *Source scan:* no `shift(-k)`, `diff(-k)`, `center=True`, `bfill` or global scalers.

## 3. Model Usage

| Model | Algorithm | Features | Target | Main hyperparameters |
|---|---|---|---|---|
| `lgb_esvn` | LightGBM | Base + ES + VN (125) | `Target/σ`, clipped ±10 | Huber, lr 0.03, 200 rounds, 31 leaves, min_data_in_leaf 500, feature/bagging fraction 0.7, L2 10 |
| `cat_full` | CatBoost | Base + MTF + HMM (118) | raw `Target` | Huber, lr 0.05, 400 rounds, depth 6, L2 10 |
| `cat_esvn` | CatBoost | all 156 | `Target/σ`, clipped ±10 | same as `cat_full` |

- **Training:** data from 2018 up to the start of the test period; each model with seeds 0, 1, 2 (averaged); sample weights decay with age (half-life 365 days); targets scaled to unit std so Huber δ = 1 means one standard deviation (robust to extreme returns).
- **Why these three:** from 5 candidates (plus `cat_base`, `ridge_esvn`), every subset × volatility power was scored by *mean − std of fold Pearson* on folds 0–17; this trio ranked best.
- **Post-processing (all causal):** (1) each model's prediction in σ units is divided by the std of its own predictions in the *previous* 30-day window; (2) equal-weight average, normalised again; (3) × `min(Parkinson σ, 2 × trailing 30-day median)³`; (4) × weekend weight estimated walk-forward from earlier folds only (test: weekend ×1.78, weekday ×0.89). The configuration was locked before the final run (`results/postproc_selected.json`).
- **Saved in `model.pkl`:** the 9 test-fold models, HMM parameters, feature lists, normalisation constants and weekend weights.

## 4. Results (training-period cross-validation only)

24 × 30-day freshness-aligned folds (`results/segment_A_final_cv.md`):

| Stage | Folds 6–17 mean | Std | Mean − std | Folds 18–23 mean | Positive folds |
|---|---|---|---|---|---|
| Equal-weight blend | +0.0449 | 0.0195 | +0.0254 | +0.0172 | 24/24 |
| × volatility³ | +0.0576 | 0.0183 | +0.0393 | +0.0262 | 23/24 |
| **Final (+ weekend weight)** | **+0.0587** | 0.0174 | **+0.0414** | **+0.0286** | 23/24 |

Against an alternative 5-model pipeline (Row P, `gemini_idea/`) on the same 5 × 90-day purged split, segment_A scores mean − std +0.0287 vs +0.0196 (`results/final_cv_comparison.md`). Five further variants (direction-symmetric augmentation, extra models, lower volatility power, 2-year window) did not beat A3 on both the selection and confirmation sets, so A3 was kept.

**Limitations.** Pearson on the last 6 months (folds 18–23) is about half the earlier level, suggesting a regime change. CatBoost can very rarely pick slightly different split borders on a re-run, giving predictions that differ marginally from the submitted file.
