"""
Step 2：多尺度无量纲 Alpha 因子 + 市场体制交互 (features.py)
============================================================
规则
----
1. 输出里没有原始 Open/High/Low/Close/Volume；所有指标先化为无量纲比率 / 对数差分。
2. 统一的因果滚动 Z-Score：window = 2880（30 天）的滚动均值 / 标准差都 `.shift(1)`，
   统计量不含当前行 t；结果截断到 [-5, 5]，预热期（不足 2880 行）与 σ≈0 的位置填常数 0.0。
   全文件不使用 bfill / center=True / 反向 shift / 任何拟合器。
3. 60 个 z_ 特征（动量与加速度 22 + K 线 12 + 波动率 11 + 量价 10 + 体制交互 5）。
4. `causal_sigma = rv_96.shift(1)`，下限 1e-5：供后续目标归一化 / 预测还原使用，不是模型特征。

约定：第 t 行的特征只依赖 OHLCV 的第 0..t 行；Target_t = ln(C_{t+1}/C_t) 在 t 时刻不可知。
入口：build_features(ohlcv) -> DataFrame（同索引；60 列 z_* 加 1 列 causal_sigma）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z_WIN = 2880            # 30 天
Z_CLIP = 5.0
SD_FLOOR = 1e-8         # 滚动 σ 低于此值视为常数序列（如 2012 年的停牌平盘段），z 记 0
SIGMA_FLOOR = 1e-5
EPS = 1e-9
LN2 = float(np.log(2.0))

MOM_BARS = {"15m": 1, "30m": 2, "1h": 4, "4h": 16, "12h": 48, "24h": 96, "7d": 672}
RAW_COLS = ("Open", "High", "Low", "Close", "Volume")


def zscore(x: pd.Series, window: int = Z_WIN) -> pd.Series:
    """因果滚动 z-score：统计量用 [t-window, t-1]（shift(1)），裁剪 ±5，缺失 → 0.0。"""
    x = x.replace([np.inf, -np.inf], np.nan)
    roll = x.rolling(window, min_periods=window)
    mu = roll.mean().shift(1)
    sd = roll.std().shift(1)
    z = (x - mu) / sd.where(sd > SD_FLOOR)
    return z.clip(-Z_CLIP, Z_CLIP).fillna(0.0)


def _rsi_dev(r1: pd.Series, n: int) -> pd.Series:
    """Wilder RSI / 100 − 0.5，范围 [-0.5, 0.5]；无波动时记 0。"""
    up = r1.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-r1).clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    tot = up + dn
    return (up / tot.where(tot > 0.0)).fillna(0.5) - 0.5


def _rmean(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=w).mean()


def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (ohlcv[k].astype(float) for k in RAW_COLS)
    lc = np.log(c)
    r1 = lc.diff()                                   # ln(C_t / C_{t-1})：t 时刻已知
    lv = np.log1p(v)
    rng = h - l + EPS * c                            # K 线振幅（相对价格量级的 eps，避免平盘 0/0）
    F: dict[str, pd.Series] = {}

    # ---- 1) 多周期动量 / 加速度 / 滞后 / RSI / EMA 偏离 ----------------------
    for name, k in MOM_BARS.items():
        mom = lc.diff(k)                             # k 根 K 线累计对数收益
        F[f"z_mom_{name}"] = zscore(mom)
        F[f"z_acc_{name}"] = zscore(mom.diff())      # 该收益的一阶差分
    F["z_ret_lag1"] = zscore(r1.shift(1))
    F["z_ret_lag2"] = zscore(r1.shift(2))
    for n in (14, 56, 96):
        F[f"z_rsi_dev_{n}"] = zscore(_rsi_dev(r1, n))
    for n in (16, 96, 672):
        F[f"z_ema_dev_{n}"] = zscore(lc - lc.ewm(span=n, adjust=False).mean())

    # ---- 2) K 线微观结构 ------------------------------------------------------
    body = (c - o) / rng
    clpos = (c - l) / rng - 0.5
    upper = (h - np.maximum(o, c)) / rng
    lower = (np.minimum(o, c) - l) / rng
    for name, s in (("body", body), ("clpos", clpos), ("upper", upper), ("lower", lower)):
        F[f"z_{name}"] = zscore(s)
        for sp in (4, 16):
            F[f"z_{name}_ewm{sp}"] = zscore(s.ewm(span=sp, adjust=False).mean())

    # ---- 3) 多尺度波动率聚集 --------------------------------------------------
    hl2 = np.log(h / l) ** 2
    co2 = np.log(c / o) ** 2
    gk_bar = 0.5 * hl2 - (2.0 * LN2 - 1.0) * co2
    park_bar = hl2 / (4.0 * LN2)
    r2 = r1 ** 2
    gk, rv = {}, {}
    for w in (4, 16, 96, 672):
        rv[w] = np.sqrt(_rmean(r2, w))
        gk[w] = np.sqrt(_rmean(gk_bar, w).clip(lower=0.0))
    for w in (16, 96, 672):
        F[f"z_gk_{w}"] = zscore(gk[w])
        F[f"z_park_{w}"] = zscore(np.sqrt(_rmean(park_bar, w)))
        F[f"z_rv_{w}"] = zscore(rv[w])
    F["z_volratio_rv_4_96"] = zscore(np.log((rv[4] + EPS) / (rv[96] + EPS)))
    F["z_volratio_gk_16_672"] = zscore(np.log((gk[16] + EPS) / (gk[672] + EPS)))

    # ---- 4) 量价背离与流动性 --------------------------------------------------
    dlv1 = lv.diff(1)
    for k in (1, 4, 96):
        F[f"z_dlogv_{k}"] = zscore(lv.diff(k))
    for w in (96, 672):
        F[f"z_vsurp_{w}"] = zscore(lv - _rmean(lv, w))
    for w in (16, 96):
        F[f"z_corr_cv_{w}"] = zscore(r1.rolling(w, min_periods=w).corr(dlv1))
    dvol = c * v
    for w in (16, 96, 672):                          # log Amihud：log(均|r|) − log(均成交额)
        F[f"z_amihud_{w}"] = zscore(np.log(_rmean(r1.abs(), w) + 1e-12) - np.log(_rmean(dvol, w) + 1.0))

    # ---- 5) 二阶体制切换交互（乘积后再裁剪到 ±5） ----------------------------
    def clip5(s: pd.Series) -> pd.Series:
        return s.clip(-Z_CLIP, Z_CLIP)

    F["z_inter_mom_volratio"] = clip5(F["z_mom_15m"] * F["z_volratio_rv_4_96"])
    F["z_inter_mom30_volratio"] = clip5(F["z_mom_30m"] * F["z_volratio_rv_4_96"])
    F["z_inter_clpos_trend"] = clip5(F["z_clpos"] * F["z_ema_dev_96"])
    F["z_inter_body_vsurp"] = clip5(F["z_body"] * F["z_vsurp_96"])
    F["z_inter_rev_regime"] = clip5(F["z_mom_30m"] * F["z_mom_24h"])

    out = pd.DataFrame(F, index=ohlcv.index)
    # 因果前序波动率：t 行只用到 ≤ t-1 行的 rv_96；预热期取下限（常数，非回填）
    out["causal_sigma"] = rv[96].shift(1).clip(lower=SIGMA_FLOOR).fillna(SIGMA_FLOOR)
    assert not set(RAW_COLS) & set(out.columns), "输出不得包含原始 OHLCV"
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """模型输入特征（不含 causal_sigma）。"""
    return [c for c in df.columns if c.startswith("z_")]
