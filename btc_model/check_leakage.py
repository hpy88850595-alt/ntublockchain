"""截断检查：在全量数据和截断数据上分别计算因子，截断点之前的行必须完全一致。"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from btc_model.features import load_ohlcv, base_features, mtf_features, fit_hmm, hmm_filter

df = load_ohlcv("data/train.csv", "test.csv")
df = df[df.Timestamp >= "2017-06-01"].reset_index(drop=True)
params = fit_hmm(df, fit_end="2023-01-01")
full = pd.concat([base_features(df), mtf_features(df), hmm_filter(df, params)], axis=1)
rng = np.random.default_rng(0)
bad = 0
for cut in sorted(rng.integers(len(df) // 2, len(df) - 10, 5)):
    sub = df.iloc[:cut].reset_index(drop=True)
    part = pd.concat([base_features(sub), mtf_features(sub), hmm_filter(sub, params)], axis=1)
    a, b = full.iloc[cut - 200:cut].values, part.iloc[cut - 200:cut].values
    diff = ~np.isclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True)
    cols = full.columns[diff.any(0)].tolist()
    bad += len(cols)
    print(f"cut={cut} ({df.Timestamp[cut-1]}): mismatched cols = {cols}")
print("features:", full.shape[1], "PASS" if bad == 0 else "FAIL")
