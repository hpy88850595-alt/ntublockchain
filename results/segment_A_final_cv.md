# segment_A (final model) -- 24 x 30-day freshness-aligned validation

Each fold trains on data up to 1 hour before the fold starts; folds 6-17 are the selection set, folds 18-23 the confirmation set.

| Stage | Folds 6-17 mean | Std | Mean - std | Folds 18-23 mean | All 24 folds mean | Positive folds |
|---|---|---|---|---|---|---|
| z-space (equal-weight blend) | +0.0449 | 0.0195 | +0.0254 | +0.0172 | +0.0365 | 24/24 |
| x sigma^p | +0.0576 | 0.0183 | +0.0393 | +0.0262 | +0.0509 | 23/24 |
| final (+ weekend weights) | +0.0587 | 0.0174 | +0.0414 | +0.0286 | +0.0521 | 23/24 |

Per fold (final): F0 +0.0625, F1 +0.0922, F2 +0.0852, F3 +0.0050, F4 +0.0460, F5 +0.0827, F6 +0.0277, F7 +0.0379, F8 +0.0441, F9 +0.0783, F10 +0.0786, F11 +0.0852, F12 +0.0412, F13 +0.0535, F14 +0.0643, F15 +0.0625, F16 +0.0710, F17 +0.0606, F18 +0.0159, F19 +0.0039, F20 +0.0649, F21 -0.0027, F22 +0.0613, F23 +0.0286

Weekend weights used for the test fold: weekend x1.776, weekday x0.892

The comparison with Row P on the same 5 x 90-day split is in `results/final_cv_comparison.md`.

## Leakage audit

- Future-tampering tests (15): all mismatched_cols == 0 = True, bit-identical = True, test is sensitive = True
- Static scan: features.py: found .fit() (nothing should be fitted at the feature stage); features.py: found fillna (no filling allowed; NaN is left to the model) (`.fit()` is the HMM fit on training data before 2024-01; `fillna(0.0)` is a constant fill of the HMM inputs during warm-up)
- Determinism: max abs difference between two training runs 2.8e-17
