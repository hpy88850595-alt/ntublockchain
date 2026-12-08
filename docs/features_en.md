## Appendix: all 156 features

Every feature uses only the current bar and earlier bars. Columns: **Models** L = lgb_esvn, F = cat_full, E = cat_esvn; **Gain rank** = combined split-gain rank across the three models (1 = most important); **Permutation** = drop in the final Pearson (x100) on the 24 validation folds when the feature is shuffled (t-value in brackets; |t| > 2 is significant).

### Base features (87)

Rationale: returns, volatility, candle shape, volume / liquidity, trend and oscillators, distribution shape and calendar effects of the 15-minute bars.

| Feature | Definition | Models | Gain rank | Permutation x100 (t) |
|---|---|---|---|---|
| `ret_lag0` | log return of the current bar, log(C_t/C_{t-1}) | LFE | 79 | +0.065 (+2.0) |
| `ret_lag1` | log return of the bar 1 bars ago | LFE | 9 | +0.294 (+1.7) |
| `ret_lag2` | log return of the bar 2 bars ago | LFE | 25 | +0.053 (+1.2) |
| `ret_lag3` | log return of the bar 3 bars ago | LFE | 3 | -0.059 (-1.0) |
| `ret_lag4` | log return of the bar 4 bars ago | LFE | 19 | -0.002 (-0.0) |
| `ret_lag5` | log return of the bar 5 bars ago | LFE | 6 | +0.065 (+1.1) |
| `ret_lag6` | log return of the bar 6 bars ago | LFE | 7 | -0.012 (-0.1) |
| `ret_lag7` | log return of the bar 7 bars ago | LFE | 16 | +0.011 (+0.3) |
| `ret_2` | cumulative log return over the past 2 bars (30 min), log(C_t/C_{t-w}) | LFE | 5 | +0.123 (+1.9) |
| `ret_4` | cumulative log return over the past 4 bars (1 hour), log(C_t/C_{t-w}) | LFE | 21 | +0.086 (+1.1) |
| `ret_8` | cumulative log return over the past 8 bars (2 hours), log(C_t/C_{t-w}) | LFE | 70 | +0.039 (+1.2) |
| `ret_16` | cumulative log return over the past 16 bars (4 hours), log(C_t/C_{t-w}) | LFE | 123 | +0.023 (+0.7) |
| `ret_32` | cumulative log return over the past 32 bars (8 hours), log(C_t/C_{t-w}) | LFE | 116 | +0.131 (+1.8) |
| `ret_96` | cumulative log return over the past 96 bars (1 day), log(C_t/C_{t-w}) | LFE | 124 | +0.004 (+0.1) |
| `ret_192` | cumulative log return over the past 192 bars (2 days), log(C_t/C_{t-w}) | LFE | 115 | -0.025 (-0.7) |
| `ret_672` | cumulative log return over the past 672 bars (7 days), log(C_t/C_{t-w}) | LFE | 98 | -0.072 (-2.4) |
| `vol_4` | std of 15-minute returns over the past 4 bars (1 hour) (realised volatility) | LFE | 29 | +0.189 (+3.1) |
| `vol_8` | std of 15-minute returns over the past 8 bars (2 hours) (realised volatility) | LFE | 80 | +0.036 (+1.2) |
| `vol_16` | std of 15-minute returns over the past 16 bars (4 hours) (realised volatility) | LFE | 129 | -0.005 (-0.2) |
| `vol_32` | std of 15-minute returns over the past 32 bars (8 hours) (realised volatility) | LFE | 106 | +0.005 (+0.1) |
| `vol_96` | std of 15-minute returns over the past 96 bars (1 day) (realised volatility) | LFE | 114 | +0.042 (+1.8) |
| `vol_192` | std of 15-minute returns over the past 192 bars (2 days) (realised volatility) | LFE | 66 | -0.002 (-0.1) |
| `vol_672` | std of 15-minute returns over the past 672 bars (7 days) (realised volatility) | LFE | 39 | -0.035 (-1.2) |
| `zret_4` | cumulative return over the past 4 bars (1 hour) / (volatility x sqrt(w)): volatility-adjusted trend strength | LFE | 55 | +0.099 (+2.1) |
| `zret_16` | cumulative return over the past 16 bars (4 hours) / (volatility x sqrt(w)): volatility-adjusted trend strength | LFE | 77 | +0.065 (+1.8) |
| `zret_96` | cumulative return over the past 96 bars (1 day) / (volatility x sqrt(w)): volatility-adjusted trend strength | LFE | 60 | +0.170 (+2.5) |
| `zret_672` | cumulative return over the past 672 bars (7 days) / (volatility x sqrt(w)): volatility-adjusted trend strength | LFE | 10 | -0.067 (-2.5) |
| `volratio_16_96` | short / long volatility ratio: vol_16 / vol_96 | LFE | 57 | +0.014 (+0.3) |
| `volratio_4_32` | short / long volatility ratio: vol_4 / vol_32 | LFE | 17 | -0.029 (-0.5) |
| `volratio_96_672` | short / long volatility ratio: vol_96 / vol_672 | LFE | 88 | +0.053 (+1.3) |
| `park_4` | Parkinson volatility (from log(High/Low)^2), window 4 bars (1 hour) | LFE | 34 | +0.034 (+0.6) |
| `park_16` | Parkinson volatility (from log(High/Low)^2), window 16 bars (4 hours) | LFE | 103 | -0.006 (-0.3) |
| `park_96` | Parkinson volatility (from log(High/Low)^2), window 96 bars (1 day) | LFE | 104 | +0.014 (+0.4) |
| `hl_range` | range of the current bar, log(High/Low) | LFE | 32 | +0.032 (+0.5) |
| `body` | body of the current bar, log(Close/Open); positive = up bar | LFE | 87 | +0.046 (+1.6) |
| `upper_shadow` | upper shadow, log(High / max(Open, Close)) | LFE | 4 | +0.094 (+0.6) |
| `lower_shadow` | lower shadow, log(min(Open, Close) / Low) | LFE | 8 | +0.013 (+0.2) |
| `close_pos` | position of the close within the bar's range, (C-L)/(H-L) - 0.5, in [-0.5, 0.5] | LFE | 1 | +0.164 (+0.6) |
| `hl_range_lag1` | hl_range of the bar 1 bars ago | LFE | 59 | -0.002 (-0.0) |
| `close_pos_lag1` | close_pos of the bar 1 bars ago | LFE | 58 | +0.093 (+1.8) |
| `hl_range_lag2` | hl_range of the bar 2 bars ago | LFE | 24 | +0.104 (+2.5) |
| `close_pos_lag2` | close_pos of the bar 2 bars ago | LFE | 85 | +0.000 (+0.0) |
| `logvol` | volume of the current bar, log(1+Volume) | LFE | 22 | -0.011 (-0.2) |
| `volz_16` | z-score of log volume over the past 16 bars (4 hours) | LFE | 28 | -0.013 (-0.2) |
| `volz_96` | z-score of log volume over the past 96 bars (1 day) | LFE | 72 | +0.066 (+1.7) |
| `volz_672` | z-score of log volume over the past 672 bars (7 days) | LFE | 35 | +0.071 (+1.3) |
| `volume_ratio_96` | current volume / average volume over the past day | LFE | 110 | -0.027 (-0.6) |
| `signed_logvol` | signed volume: sign(return) x log(1+Volume) | LFE | 74 | +0.026 (+0.9) |
| `dollarvol_z96` | z-score of dollar volume log(1+Volume x Close) over the past day | LFE | 65 | +0.027 (+0.4) |
| `dev_sma_8` | deviation of log price from its 8 bars (2 hours) simple moving average | LFE | 44 | -0.047 (-0.7) |
| `dev_sma_16` | deviation of log price from its 16 bars (4 hours) simple moving average | LFE | 84 | +0.068 (+1.7) |
| `dev_sma_32` | deviation of log price from its 32 bars (8 hours) simple moving average | LFE | 119 | +0.089 (+2.0) |
| `dev_sma_96` | deviation of log price from its 96 bars (1 day) simple moving average | LFE | 130 | +0.008 (+0.4) |
| `dev_sma_192` | deviation of log price from its 192 bars (2 days) simple moving average | LFE | 113 | +0.057 (+2.8) |
| `dev_sma_672` | deviation of log price from its 672 bars (7 days) simple moving average | LFE | 145 | +0.016 (+0.9) |
| `ema_8_32` | EMA8 - EMA32 (log price), short-term trend | LFE | 127 | +0.010 (+0.4) |
| `ema_32_192` | EMA32 - EMA192, medium-term trend | LFE | 120 | -0.012 (-0.8) |
| `ema_96_672` | EMA96 - EMA672, long-term trend | LFE | 142 | -0.039 (-1.3) |
| `rsi_6` | RSI (6 periods, Wilder smoothing), centred to [-0.5, 0.5] | LFE | 37 | +0.050 (+1.0) |
| `rsi_14` | RSI (14 periods, Wilder smoothing), centred to [-0.5, 0.5] | LFE | 132 | -0.007 (-0.2) |
| `rsi_48` | RSI (48 periods, Wilder smoothing), centred to [-0.5, 0.5] | LFE | 134 | +0.010 (+0.4) |
| `boll_z_20` | Bollinger z-score: (Close - 20-period mean) / 20-period std | LFE | 45 | -0.033 (-0.8) |
| `boll_z_96` | Bollinger z-score: (Close - 96-period mean) / 96-period std | LFE | 63 | +0.008 (+0.2) |
| `dist_max_16` | log distance of the close from the highest high of the past 16 bars (4 hours) | LFE | 62 | +0.003 (+0.1) |
| `dist_min_16` | log distance of the close from the lowest low of the past 16 bars (4 hours) | LFE | 89 | +0.052 (+1.2) |
| `range_pos_16` | position of the close within the high-low range of the past 16 bars (4 hours), minus 0.5 | LFE | 12 | +0.091 (+2.5) |
| `dist_max_96` | log distance of the close from the highest high of the past 96 bars (1 day) | LFE | 33 | +0.024 (+0.5) |
| `dist_min_96` | log distance of the close from the lowest low of the past 96 bars (1 day) | LFE | 49 | +0.035 (+0.9) |
| `range_pos_96` | position of the close within the high-low range of the past 96 bars (1 day), minus 0.5 | LFE | 67 | -0.016 (-0.2) |
| `dist_max_672` | log distance of the close from the highest high of the past 672 bars (7 days) | LFE | 96 | +0.020 (+0.7) |
| `dist_min_672` | log distance of the close from the lowest low of the past 672 bars (7 days) | LFE | 18 | +0.008 (+0.2) |
| `autocorr_96` | lag-1 autocorrelation of returns over the past 96 bars (1 day) | LFE | 26 | +0.153 (+2.0) |
| `autocorr_672` | lag-1 autocorrelation of returns over the past 672 bars (7 days) | LFE | 14 | +0.029 (+0.7) |
| `skew_96` | skewness of returns over the past day | LFE | 13 | +0.001 (+0.0) |
| `kurt_96` | kurtosis of returns over the past day | LFE | 51 | -0.078 (-2.5) |
| `hour_sin` | sine encoding of the time of day (UTC) | LFE | 42 | +0.003 (+0.1) |
| `hour_cos` | cosine encoding of the time of day (UTC) | LFE | 11 | +0.007 (+0.1) |
| `dow_sin` | sine encoding of the day of week (incl. hour) | LFE | 56 | +0.000 (+0.0) |
| `dow_cos` | cosine encoding of the day of week (incl. hour) | LFE | 30 | +0.011 (+0.2) |
| `minute` | quarter-hour of the bar within the hour (minute/15 = 0, 1, 2, 3) | LFE | 92 | +0.103 (+1.5) |
| `zero_vol_96` | number of zero-volume bars over the past day (always 0 in recent years) | LFE | 156 | -0.000 (-1.0) |
| `abs_ret` | absolute return of the current bar | LFE | 20 | +0.112 (+3.1) |
| `ret_over_vol96` | current return / volatility over the past day | LFE | 31 | +0.033 (+0.7) |
| `ret_x_range` | sign(return) x range of the current bar | LFE | 41 | +0.083 (+2.2) |
| `macd` | MACD: EMA12 - EMA26 (of log price) | LFE | 136 | +0.017 (+0.5) |
| `macd_hist` | MACD histogram: MACD - 9-period EMA of MACD | LFE | 75 | +0.133 (+2.1) |
| `amihud_96` | Amihud illiquidity: mean of \|return\| / dollar volume over the past day (log) | LFE | 2 | +0.027 (+0.3) |

### Multi-timeframe (MTF) features (27)

Rationale: completed 1h / 4h / 1d bars give slower context that single 15-minute bars cannot see.

| Feature | Definition | Models | Gain rank | Permutation x100 (t) |
|---|---|---|---|---|
| `1h_ret_l1` | log return of the last completed 1-hour bar | FE | 15 | +0.028 (+0.3) |
| `1h_ret_l2` | log return of the second-to-last completed 1-hour bar | FE | 93 | +0.010 (+0.4) |
| `1h_ret_l3` | log return of the third-to-last completed 1-hour bar | FE | 71 | -0.003 (-0.1) |
| `1h_vol20` | 20-period std of completed 1-hour bar returns | FE | 64 | +0.033 (+0.6) |
| `1h_rsi14` | 1-hour RSI(14) | FE | 133 | +0.060 (+1.6) |
| `1h_dev_ema20` | deviation of the 1-hour close from its 20-period EMA | FE | 155 | -0.015 (-0.5) |
| `1h_range` | range log(H/L) of the last completed 1-hour bar | FE | 99 | +0.026 (+0.8) |
| `1h_volz20` | z-score of 1-hour volume over 20 periods | FE | 73 | -0.019 (-0.4) |
| `1h_partial_ret` | return of the current, unfinished 1-hour bar from its open until now | FE | 48 | +0.110 (+2.4) |
| `4h_ret_l1` | log return of the last completed 4-hour bar | FE | 53 | +0.099 (+1.4) |
| `4h_ret_l2` | log return of the second-to-last completed 4-hour bar | FE | 109 | +0.013 (+0.3) |
| `4h_ret_l3` | log return of the third-to-last completed 4-hour bar | FE | 122 | -0.012 (-0.5) |
| `4h_vol20` | 20-period std of completed 4-hour bar returns | FE | 46 | +0.019 (+0.4) |
| `4h_rsi14` | 4-hour RSI(14) | FE | 117 | -0.063 (-1.8) |
| `4h_dev_ema20` | deviation of the 4-hour close from its 20-period EMA | FE | 153 | +0.003 (+0.2) |
| `4h_range` | range log(H/L) of the last completed 4-hour bar | FE | 68 | +0.056 (+1.6) |
| `4h_volz20` | z-score of 4-hour volume over 20 periods | FE | 128 | +0.088 (+2.5) |
| `4h_partial_ret` | return of the current, unfinished 4-hour bar from its open until now | FE | 86 | +0.116 (+1.8) |
| `1d_ret_l1` | log return of the last completed 1-day bar | FE | 112 | +0.012 (+0.6) |
| `1d_ret_l2` | log return of the second-to-last completed 1-day bar | FE | 143 | +0.017 (+0.8) |
| `1d_ret_l3` | log return of the third-to-last completed 1-day bar | FE | 135 | +0.005 (+0.2) |
| `1d_vol20` | 20-period std of completed 1-day bar returns | FE | 90 | -0.012 (-0.4) |
| `1d_rsi14` | 1-day RSI(14) | FE | 43 | +0.057 (+0.9) |
| `1d_dev_ema20` | deviation of the 1-day close from its 20-period EMA | FE | 146 | -0.003 (-0.2) |
| `1d_range` | range log(H/L) of the last completed 1-day bar | FE | 149 | +0.036 (+1.5) |
| `1d_volz20` | z-score of 1-day volume over 20 periods | FE | 137 | +0.023 (+1.0) |
| `1d_partial_ret` | return of the current, unfinished 1-day bar from its open until now | FE | 126 | +0.095 (+3.1) |

### HMM regime features (4)

Rationale: a 3-state Gaussian HMM (fitted on 2018-01 -> 2024-01 only) filtered forward in time gives the probability of a low / medium / high volatility regime.

| Feature | Definition | Models | Gain rank | Permutation x100 (t) |
|---|---|---|---|---|
| `hmm_p0` | filtered probability of the HMM low-volatility state | FE | 50 | +0.036 (+1.3) |
| `hmm_p1` | filtered probability of the HMM medium-volatility state | FE | 111 | +0.029 (+1.4) |
| `hmm_p2` | filtered probability of the HMM high-volatility state | FE | 154 | +0.007 (+0.4) |
| `hmm_state_exp` | expected HMM state = sum k * p_k (0 low -> 2 high) | FE | 151 | -0.016 (-0.7) |

### Exponentially smoothed (ES) features (24)

Rationale: EWM smoothing of noisy single-bar features raises their signal-to-noise ratio.

| Feature | Definition | Models | Gain rank | Permutation x100 (t) |
|---|---|---|---|---|
| `es_ret_lag0_4` | exponential smoothing of ret_lag0 (divided by sigma first), EWM half-life 4 bars (1 hour) | LE | 69 | +0.034 (+1.4) |
| `es_ret_lag0_16` | exponential smoothing of ret_lag0 (divided by sigma first), EWM half-life 16 bars (4 hours) | LE | 125 | +0.070 (+3.1) |
| `es_ret_lag0_96` | exponential smoothing of ret_lag0 (divided by sigma first), EWM half-life 96 bars (1 day) | LE | 150 | +0.016 (+0.9) |
| `es_body_4` | exponential smoothing of body (divided by sigma first), EWM half-life 4 bars (1 hour) | LE | 47 | +0.025 (+0.6) |
| `es_body_16` | exponential smoothing of body (divided by sigma first), EWM half-life 16 bars (4 hours) | LE | 131 | +0.014 (+0.7) |
| `es_body_96` | exponential smoothing of body (divided by sigma first), EWM half-life 96 bars (1 day) | LE | 147 | -0.005 (-0.3) |
| `es_close_pos_4` | exponential smoothing of close_pos, EWM half-life 4 bars (1 hour) | LE | 76 | +0.049 (+0.7) |
| `es_close_pos_16` | exponential smoothing of close_pos, EWM half-life 16 bars (4 hours) | LE | 105 | -0.022 (-1.1) |
| `es_close_pos_96` | exponential smoothing of close_pos, EWM half-life 96 bars (1 day) | LE | 61 | -0.009 (-0.3) |
| `es_signed_logvol_4` | exponential smoothing of signed_logvol, EWM half-life 4 bars (1 hour) | LE | 36 | +0.024 (+0.9) |
| `es_signed_logvol_16` | exponential smoothing of signed_logvol, EWM half-life 16 bars (4 hours) | LE | 118 | +0.020 (+1.1) |
| `es_signed_logvol_96` | exponential smoothing of signed_logvol, EWM half-life 96 bars (1 day) | LE | 91 | +0.015 (+1.2) |
| `es_volz_96_4` | exponential smoothing of volz_96, EWM half-life 4 bars (1 hour) | LE | 78 | +0.019 (+0.8) |
| `es_volz_96_16` | exponential smoothing of volz_96, EWM half-life 16 bars (4 hours) | LE | 95 | -0.004 (-0.2) |
| `es_volz_96_96` | exponential smoothing of volz_96, EWM half-life 96 bars (1 day) | LE | 54 | +0.011 (+0.4) |
| `es_ret_over_vol96_4` | exponential smoothing of ret_over_vol96, EWM half-life 4 bars (1 hour) | LE | 100 | -0.005 (-0.2) |
| `es_ret_over_vol96_16` | exponential smoothing of ret_over_vol96, EWM half-life 16 bars (4 hours) | LE | 152 | -0.009 (-0.3) |
| `es_ret_over_vol96_96` | exponential smoothing of ret_over_vol96, EWM half-life 96 bars (1 day) | LE | 141 | -0.031 (-0.9) |
| `es_ret_x_range_4` | exponential smoothing of ret_x_range (divided by sigma first), EWM half-life 4 bars (1 hour) | LE | 27 | +0.015 (+0.3) |
| `es_ret_x_range_16` | exponential smoothing of ret_x_range (divided by sigma first), EWM half-life 16 bars (4 hours) | LE | 81 | -0.004 (-0.2) |
| `es_ret_x_range_96` | exponential smoothing of ret_x_range (divided by sigma first), EWM half-life 96 bars (1 day) | LE | 94 | +0.008 (+0.4) |
| `es_hl_range_4` | exponential smoothing of hl_range (divided by sigma first), EWM half-life 4 bars (1 hour) | LE | 52 | +0.027 (+1.0) |
| `es_hl_range_16` | exponential smoothing of hl_range (divided by sigma first), EWM half-life 16 bars (4 hours) | LE | 102 | +0.055 (+1.8) |
| `es_hl_range_96` | exponential smoothing of hl_range (divided by sigma first), EWM half-life 96 bars (1 day) | LE | 97 | +0.040 (+0.9) |

### Volatility-normalised (VN) features (14)

Rationale: dividing by sigma x sqrt(w) makes trend features comparable across calm and volatile regimes.

| Feature | Definition | Models | Gain rank | Permutation x100 (t) |
|---|---|---|---|---|
| `vn_ret_1` | cumulative return over the past 1 bars (15 min) / (sigma x sqrt(w)) | LE | 40 | +0.024 (+0.9) |
| `vn_ret_2` | cumulative return over the past 2 bars (30 min) / (sigma x sqrt(w)) | LE | 23 | +0.035 (+0.8) |
| `vn_ret_4` | cumulative return over the past 4 bars (1 hour) / (sigma x sqrt(w)) | LE | 38 | +0.038 (+0.9) |
| `vn_ret_8` | cumulative return over the past 8 bars (2 hours) / (sigma x sqrt(w)) | LE | 108 | -0.002 (-0.1) |
| `vn_ret_16` | cumulative return over the past 16 bars (4 hours) / (sigma x sqrt(w)) | LE | 121 | +0.007 (+0.4) |
| `vn_ret_32` | cumulative return over the past 32 bars (8 hours) / (sigma x sqrt(w)) | LE | 83 | +0.031 (+1.1) |
| `vn_ret_96` | cumulative return over the past 96 bars (1 day) / (sigma x sqrt(w)) | LE | 101 | +0.075 (+1.7) |
| `vn_dev_sma_8` | deviation of log price from its 8 bars (2 hours) moving average / (sigma x sqrt(w)) | LE | 82 | +0.048 (+0.7) |
| `vn_dev_sma_32` | deviation of log price from its 32 bars (8 hours) moving average / (sigma x sqrt(w)) | LE | 140 | +0.020 (+0.7) |
| `vn_dev_sma_96` | deviation of log price from its 96 bars (1 day) moving average / (sigma x sqrt(w)) | LE | 107 | +0.060 (+3.2) |
| `vn_dev_sma_672` | deviation of log price from its 672 bars (7 days) moving average / (sigma x sqrt(w)) | LE | 139 | +0.022 (+1.4) |
| `vn_ema_8_32` | (EMA8 - EMA32) / sigma | LE | 148 | +0.045 (+2.2) |
| `vn_ema_32_192` | (EMA32 - EMA192) / sigma | LE | 138 | -0.018 (-1.3) |
| `vn_ema_96_672` | (EMA96 - EMA672) / sigma | LE | 144 | -0.010 (-0.7) |
