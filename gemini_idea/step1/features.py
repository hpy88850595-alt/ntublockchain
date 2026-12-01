"""
占位因果特征 (features.py) —— 仅用于演示泄露自检，Step 2 再替换为真实特征。
约束：只使用 t 及之前的行；滚动窗口一律后向 (center=False)、min_periods=window，
不使用任何全样本统计量，不做反向填充。
入口：build_features(ohlcv: DataFrame[Open,High,Low,Close,Volume], DatetimeIndex) -> DataFrame（同索引）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BAR = 96  # 一天的 K 线数


def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (ohlcv[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    lc = np.log(c)
    r1 = lc.diff()                                    # ln(C_t / C_{t-1})，截止 t 的已实现收益
    f = {}
    for k in (1, 4, 16, BAR):
        f[f"ret_{k}"] = lc.diff(k)
    for w in (16, BAR, 7 * BAR):
        f[f"vol_{w}"] = r1.rolling(w, min_periods=w).std()
    f["hl_range"] = np.log(h / l)
    f["co_body"] = np.log(c / o)
    f["close_pos"] = (c - l) / (h - l).replace(0.0, np.nan)
    lv = np.log1p(v)
    f["vol_z_96"] = (lv - lv.rolling(BAR, min_periods=BAR).mean()) / lv.rolling(BAR, min_periods=BAR).std()
    f["ret_ewm_16"] = r1.ewm(span=16, adjust=False).mean()
    f["mom_dev_96"] = lc - lc.rolling(BAR, min_periods=BAR).mean()
    idx = ohlcv.index
    ang = 2 * np.pi * (idx.hour * 60 + idx.minute) / (24 * 60)
    f["tod_sin"], f["tod_cos"] = np.sin(ang), np.cos(ang)
    out = pd.DataFrame(f, index=ohlcv.index)
    return out.replace([np.inf, -np.inf], np.nan)
