"""
特征 v2 (features_v2.py)：在 Step 2 的 60 个特征之上追加 26 个因果因子（features.py 保持不变）。
同样的规则：只用 ≤ t 行；z-score 复用 features.zscore（30 天窗口、shift(1)、±5、预热期 0.0）；
无 bfill / center=True / 反向 shift / 拟合器。新增：
  长周期动量 z_mom_3d/14d；波动率标准化动量 z_vnmom_4/16/96；区间位置 z_pos_96/672；突破距离 z_brk_hi/lo_96；
  收益偏度/峰度 z_skew_96/z_kurt_96；带符号成交量 z_sv_16/96；成交量加权收益 z_vwret_16/96；
  收益自相关 z_ac1_96；方差比 z_vr_4_672；效率比 z_er_16/96；周期时间 z_tod_sin/cos、z_dow_sin/cos（确定性函数，不做 z-score）；
  3 个交互项 z_inter_vnmom_volratio / z_inter_brk_vsurp / z_inter_er_mom。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features as FE

EPS = FE.EPS
Z = FE.zscore
RM = FE._rmean
NEW_BASE_PREFIXES = ("z_mom_3d", "z_mom_14d", "z_vnmom", "z_pos", "z_brk", "z_skew", "z_kurt", "z_sv", "z_vwret",
                     "z_ac1", "z_vr", "z_er", "z_tod", "z_dow")


def build_features_v2(ohlcv: pd.DataFrame) -> pd.DataFrame:
    base = FE.build_features(ohlcv)
    o, h, l, c, v = (ohlcv[k].astype(float) for k in FE.RAW_COLS)
    lc = np.log(c)
    r1 = lc.diff()
    lv = np.log1p(v)
    rv96 = np.sqrt(RM(r1 ** 2, 96)).clip(lower=FE.SIGMA_FLOOR)
    body = (c - o) / (h - l + EPS * c)
    F: dict[str, pd.Series] = {}

    F["z_mom_3d"] = Z(lc.diff(288))
    F["z_mom_14d"] = Z(lc.diff(1344))
    for k in (4, 16, 96):                                   # 动量 / (σ·√k)：近似 t 统计量
        F[f"z_vnmom_{k}"] = Z(lc.diff(k) / (rv96 * np.sqrt(k)))
    for w in (96, 672):                                     # 收盘在滚动区间中的位置
        lo, hi = l.rolling(w, min_periods=w).min(), h.rolling(w, min_periods=w).max()
        F[f"z_pos_{w}"] = Z((c - lo) / (hi - lo + EPS * c) - 0.5)
    hi_prev = h.rolling(96, min_periods=96).max().shift(1)  # 前 96 根的最高 / 最低（不含当前根）
    lo_prev = l.rolling(96, min_periods=96).min().shift(1)
    F["z_brk_hi_96"] = Z(np.log(c / hi_prev) / rv96)
    F["z_brk_lo_96"] = Z(np.log(c / lo_prev) / rv96)
    F["z_skew_96"] = Z(r1.rolling(96, min_periods=96).skew())
    F["z_kurt_96"] = Z(r1.rolling(96, min_periods=96).kurt())
    sv = body * lv
    for w in (16, 96):
        F[f"z_sv_{w}"] = Z(RM(sv, w))
        F[f"z_vwret_{w}"] = Z(RM(r1 * v, w) / (RM(v, w) + 1e-12))
    F["z_ac1_96"] = Z(r1.rolling(96, min_periods=96).corr(r1.shift(1)))
    var4 = lc.diff(4).rolling(672, min_periods=672).var()
    var1 = r1.rolling(672, min_periods=672).var()
    F["z_vr_4_672"] = Z(np.log(var4 / (4.0 * var1) + 1e-6))
    for w in (16, 96):                                      # 效率比：净位移 / 路径长度
        F[f"z_er_{w}"] = Z((lc - lc.shift(w)).abs() / (r1.abs().rolling(w, min_periods=w).sum() + 1e-12))

    idx = ohlcv.index
    tod = 2 * np.pi * (idx.hour * 60 + idx.minute) / (24 * 60)
    dow = 2 * np.pi * idx.dayofweek / 7
    F["z_tod_sin"], F["z_tod_cos"] = pd.Series(np.sin(tod), index=idx), pd.Series(np.cos(tod), index=idx)
    F["z_dow_sin"], F["z_dow_cos"] = pd.Series(np.sin(dow), index=idx), pd.Series(np.cos(dow), index=idx)

    clip5 = lambda s: s.clip(-FE.Z_CLIP, FE.Z_CLIP)
    F["z_inter_vnmom_volratio"] = clip5(F["z_vnmom_16"] * base["z_volratio_rv_4_96"])
    F["z_inter_brk_vsurp"] = clip5(F["z_brk_hi_96"] * base["z_vsurp_96"])
    F["z_inter_er_mom"] = clip5(F["z_er_16"] * base["z_mom_1h"])

    new = pd.DataFrame(F, index=ohlcv.index).replace([np.inf, -np.inf], np.nan)
    out = pd.concat([base.drop(columns="causal_sigma"), new, base[["causal_sigma"]]], axis=1)
    assert not set(FE.RAW_COLS) & set(out.columns)
    return out
