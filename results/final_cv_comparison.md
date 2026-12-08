# Final CV comparison: Row P vs segment_A (same 5-fold purged + embargoed split)

Validation blocks: 2025-07-23 -> 2026-10-16, 90 days per fold, purge 1 + embargo 96 bars; training-period labels only (test.csv closes are never read and no test-period score is computed).

## F0-F4

| Pipeline | F0 | F1 | F2 | F3 | F4 | Mean | Std | Mean - std | Pooled rho |
|---|---|---|---|---|---|---|---|---|---|
| Row P | +0.0476 | +0.0241 | +0.0435 | +0.0213 | +0.0203 | +0.0313 | 0.0117 | +0.0196 | +0.0334 |
| segment_A | +0.0783 | +0.0334 | +0.0631 | +0.0243 | +0.0431 | +0.0484 | 0.0197 | +0.0287 | +0.0471 |
| 50/50 standardised blend (Row P + segment_A) | +0.0703 | +0.0328 | +0.0584 | +0.0255 | +0.0325 | +0.0439 | 0.0173 | +0.0266 | +0.0437 |

## F1-F4 (each fold's blending / post-processing choices use earlier folds only: fully walk-forward)

| Pipeline | Mean | Std | Mean - std | Pooled rho |
|---|---|---|---|---|
| Row P | +0.0273 | 0.0095 | +0.0178 | +0.0313 |
| segment_A | +0.0409 | 0.0144 | +0.0265 | +0.0447 |
| 50/50 standardised blend (Row P + segment_A) | +0.0373 | 0.0125 | +0.0248 | +0.0395 |

## Notes

- **Row P**: the `gemini_idea` pipeline (SEED = 42). F1-F4 use walk-forward blending; F0 has no earlier fold and uses the prior weights, p = 1, no cap and z-mode clipping.
- **segment_A**: the A3 model of `btc_model/` (lgb_esvn / cat_full / cat_esvn, 3 seeds each) retrained on Row P's split; post-processing is the originally selected configuration (Parkinson sigma capped at 2x, sigma^3, weekend weight lambda = 1, walk-forward) with causal normalisation (divide by the previous block's std). Weekend weights per fold: [{}, {0: 0.9705622781468014, 1: 1.306078248449194}, {0: 1.063351272473623, 1: 0.6836219289215424}, {0: 1.0032425801333074, 1: 0.9539129825008197}, {0: 0.995594977268457, 1: 1.029799058102641}].
- **50/50 blend**: each pipeline's output is divided by the std of its output in the previous block (F0 uses its own), then averaged with equal weights.
- Both designs were chosen on periods that overlap these blocks (Row P's 6 ablation rounds; segment_A's 24 x 30-day folds), so both scores carry some selection bias and are not strictly out-of-sample.

## segment_A leakage audit

- Future-tampering tests: 15; all mismatched_cols == 0: True; bit-identical: True; test is sensitive: True
- Static source scan (btc_model/features.py, es_vn.py): features.py: found .fit() (nothing should be fitted at the feature stage); features.py: found fillna (no filling allowed; NaN is left to the model)
- Determinism (lgb_esvn trained twice on the same fold and seed): max abs difference 8.3e-17 (floating-point summation order of multi-threaded LightGBM; <= 1e-12, numerically reproducible)
- Fixed: the `bfill()` in `es_vn.sigma()` / `postproc.sigma_table()` was replaced by a fixed floor (affects only ~20 warm-up bars in 2017; values from 2018 on are unchanged); `postproc.fold_std_norm` normalised by the std of the whole window (including all 2,881 test bars), so the final pipeline uses `causal_fold_norm` (std of the previous window) instead.
- The `.fit()` still reported by the scan is the HMM fit on 2018-01 -> 2024-01 training data (parameters frozen afterwards, before every validation period); `fillna(0.0)` is a constant fill of the HMM inputs during warm-up. Neither is a global fit or a global-statistic fill.
