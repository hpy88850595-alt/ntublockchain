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

The definition of every feature is in `docs/features_en.md`.

### Feature importance

Two complementary views (24 validation folds): **split gain** (how often and how usefully trees split on a feature) and **permutation importance** (drop in the final Pearson when a feature or group is shuffled; t = mean / standard error across folds).

| Gain rank | Feature | Definition | | Permutation rank | Feature | Pearson drop ×100 (t) |
|---|---|---|---|---|---|---|
| 1 | `close_pos` | close position within the bar range | | 1 | `ret_lag1` | +0.29 (+1.7) |
| 2 | `amihud_96` | Amihud illiquidity, 1 day | | 2 | `vol_4` | +0.19 (+3.1) |
| 3 | `ret_lag3` | return 3 bars ago | | 3 | `zret_96` | +0.17 (+2.5) |
| 4 | `upper_shadow` | log(High / max(Open, Close)) | | 4 | `close_pos` | +0.16 (+0.6) |
| 5 | `ret_2` | 30-min cumulative return | | 5 | `autocorr_96` | +0.15 (+2.0) |
| 6 | `ret_lag5` | return 5 bars ago | | 6 | `macd_hist` | +0.13 (+2.1) |
| 7 | `ret_lag6` | return 6 bars ago | | 7 | `ret_32` | +0.13 (+1.8) |
| 8 | `lower_shadow` | log(min(Open, Close) / Low) | | 8 | `ret_2` | +0.12 (+1.9) |

Single features matter little on their own because many are correlated, so whole groups were also shuffled:

| Feature group (shuffled together) | # | Pearson drop ×100 | t | Folds hurt |
|---|---|---|---|---|
| ES + VN (all smoothed / vol-normalised) | 38 | +1.10 | +5.0 | 83% |
| Candle shape (close_pos, shadows, body, range) | 11 | +1.00 | +3.3 | 67% |
| Cumulative returns `ret_*`, `zret_*` | 14 | +0.62 | +2.9 | 75% |
| Multi-timeframe (all) | 27 | +0.59 | +2.9 | 88% |
| Volume and liquidity | 9 | +0.46 | +2.0 | 67% |
| MA / EMA / MACD / Bollinger / RSI | 16 | +0.41 | +2.3 | 71% |
| Volatility | 13 | +0.37 | +2.2 | 58% |
| HMM regime | 4 | +0.03 | +0.6 | 54% |

Candle shape, multi-horizon returns and the smoothed / volatility-normalised families carry most of the signal; the HMM probabilities add little on their own (the trees partly recover the regime from the volatility features).

### Leakage control

- **Future-tampering test** (notebook section 2): at 5 cut points (last train bar, first test bar, mid-test, start of the second half, 50th-last bar) all later OHLCV is replaced by (a) NaN, (b) random-walk noise, (c) nothing (table truncated), and all features are recomputed. In all 15 tests every earlier value is bit-identical (`mismatched_cols = 0`); the test is also checked to be sensitive (later features do change).
- **Static source scan:** the feature code contains no `shift(-k)`, `diff(-k)`, `center=True`, `bfill` or global scalers. The only `.fit()` is the HMM, fitted on 2018–2024-01 and frozen.
- **Other rules:** no global statistics or scalers, no external data, `test.csv` is used for its OHLCV only, and every selection decision uses training-period CV only.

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

## 4. Validation

- **Freshness-aligned walk-forward CV.** The final model is trained up to the start of the 30-day test period, so the 720 days before the test are split into 24 folds of 30 days; each fold's models are trained only on data up to 1 hour before that fold starts. This reproduces "train until now, predict the next 30 days" 24 times.
- **Selection vs confirmation.** Every design choice (model subset, volatility power, weekend weights) was made on folds 0–17 by **mean − std of fold Pearson** (rewarding both level and stability). Folds 18–23 (the last 6 months) were never used for a choice and serve as a confirmation set.
- **Pre-registered adoption rule** for later ideas: a candidate replaces A3 only if it beats A3 on both the selection-set mean − std and the confirmation-set mean.
- **Determinism.** Global seed 42; model seeds 0, 1, 2; retraining twice gives differences < 1e-12.

## 5. Results (training-period cross-validation only)

24 × 30-day freshness-aligned folds (`results/segment_A_final_cv.md`):

| Stage | Folds 6–17 mean | Std | Mean − std | Folds 18–23 mean | Positive folds |
|---|---|---|---|---|---|
| Equal-weight blend | +0.0449 | 0.0195 | +0.0254 | +0.0172 | 24/24 |
| × volatility³ | +0.0576 | 0.0183 | +0.0393 | +0.0262 | 23/24 |
| **Final (+ weekend weight)** | **+0.0587** | 0.0174 | **+0.0414** | **+0.0286** | 23/24 |

Per fold (final): positive in 23 of 24 folds; the only negative fold is F21 (−0.003).

**Comparison with an alternative pipeline.** Row P (`gemini_idea/`) is a walk-forward risk-adjusted blend of 5 models (LightGBM, CatBoost, CNN-GRU, Ridge, regime-Ridge). Same 5 × 90-day purged + embargoed split (2025-07 → 2026-10):

| Pipeline | Mean | Std | Mean − std | Pooled ρ |
|---|---|---|---|---|
| **segment_A (final)** | **+0.0484** | 0.0197 | **+0.0287** | **+0.0471** |
| 50/50 blend of both | +0.0439 | 0.0173 | +0.0266 | +0.0437 |
| Row P | +0.0313 | 0.0117 | +0.0196 | +0.0334 |

**Variants tested and rejected** (same 24 folds; none beats A3 on both criteria):

| Candidate | Folds 6–17 mean − std | Folds 18–23 mean | All 24 mean |
|---|---|---|---|
| **A3 (final)** | **+0.0414** | +0.0286 | **+0.0521** |
| Direction-symmetric augmentation | +0.0388 | +0.0290 | +0.0485 |
| Output-level weighting with an extra model set | +0.0384 | +0.0286 | +0.0516 |
| Four equal-weight members | +0.0354 | +0.0246 | +0.0490 |
| Volatility power 1 instead of 3 | +0.0341 | +0.0248 | +0.0449 |

**Limitations.** Pearson on the last 6 months (folds 18–23) is about half the earlier level, suggesting a regime change. CatBoost can very rarely pick slightly different split borders on a re-run, giving predictions that differ marginally from the submitted file.
