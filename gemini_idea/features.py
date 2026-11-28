"""
Module 2：平稳化微观结构 Alpha 因子工程 (Stationary micro-structure alphas)
==========================================================================

设计原则
--------
1. **只看过去**：只用 ``shift(+k)``、``diff(+k)``、向后看的 ``rolling(w)`` 与
   ``ewm``。不使用负偏移、``center=True``、``bfill``、全局拟合的缩放器
   或全局均值填充。``leakage.py`` 会扫描本文件的源码，并对拼接后的数据
   做篡改测试，用代码证明这一点。
2. **不含原始价格**：Open / High / Low / Close 是非平稳的（2012 年 4 美元，
   2026 年 8 万美元），树模型无法外推到没见过的价格区间。所有因子都是
   对数差、比值或相关系数，并且没有量纲。
3. **因果滚动 Z-Score**：每个原始因子 x 都用它**过去** W 期的均值和标准差
   做局部标准化

        z_t = (x_t − mean(x_{t−W}, …, x_{t−1})) / std(x_{t−W}, …, x_{t−1})

   统计量用 ``rolling(W).mean().shift(1)``，窗口不含当前行。这样可以消除
   市场状态漂移（例如 2017 年与 2026 年的波动率水平相差一个数量级），
   且 z_t 与当前值之间不存在"自己参与自己标准化"的偏差。
   最后用**固定常数** ±5 截断（不是数据分位数，因此不引入全局信息）。

时间约定见 ``data.py``：T 行特征可以使用 T 行本身的 OHLCV。

因子族（原始因子名 → 输出列名为 ``z_<name>``）
-----------------------------------------
A. 多周期动量与反转（Momentum & Reversal）
   - ``mom_<h>``：过去 h 的对数收益，h ∈ {15m, 30m, 1h, 4h, 12h, 24h, 7d}
   - ``acc_<h>``：收益加速度 = mom_h(t) − mom_h(t−h)（对数价格的二阶差分）
   - ``ret_lag1/2``：上一根、上上根收益（15 分钟级短程反转）
   - ``rsi_dev_<n>``：Wilder RSI − 50（超买超卖偏离）
   - ``ema_dev_<n>``：ln C − ln EMA_n（均值回归距离）
   - ``vnmom_<h>``：mom_h / (σ·√h)，波动率归一化动量（类似 t 统计量）
B. 多尺度波动率聚集（Volatility clustering）
   - ``gk_<w>``：Garman–Klass 波动率（Garman & Klass, 1980）
   - ``park_<w>``：Parkinson 极差波动率（Parkinson, 1980）
   - ``rv_<w>``：已实现波动率（收益的滚动标准差）
   - ``hl_ratio`` / ``hl_ratio_ewm16``：(H − L) / C
   - ``volratio_*``：短/长周期波动率比，如 4h / 7d（波动率状态切换）
C. K 线微观博弈结构（Candle micro-structure）
   - ``body``：实体力度 (C − O)/(H − L + ε)，多空力量对比
   - ``upper``：上影线压力 (H − max(O, C))/(H − L + ε)
   - ``lower``：下影线支撑 (min(O, C) − L)/(H − L + ε)
   - ``clpos``：收盘位置 (C − L)/(H − L + ε) − 0.5（WorldQuant Alpha#101 的思想）
   - 以及它们的 EWM 平滑（半衰期 4 / 16 根），降低单根 K 线的噪声
D. 量价背离与流动性（Volume–price & liquidity）
   - ``dlogv_<w>``：成交量对数变化率
   - ``vsurp_<w>``：成交量相对过去 w 根均值的偏离（异常放量）
   - ``corr_cv_<w>``：rolling_corr(Close, Volume)（量价同向/背离）
   - ``corr_rv_<w>``：rolling_corr(ret, Δlog V)
   - ``amihud_<w>``：Amihud (2002) 非流动性 log mean(|ret| / (V·C + ε))
   - ``vdir_<w>``：成交量加权方向 Σ sign(r)·V / Σ V（主动买卖压力代理）
E. 日历（不做 z-score）：时段与星期的 sin/cos 编码，以及 Phase 3 新增的
   **资金费率结算周期编码** ``cal_funding_sin/cos``（永续合约 UTC 00:00 / 08:00 /
   16:00 结算，周期 8 小时，cos = 1 落在结算后第一根 K 线）。它们本身有界、
   平稳、由时间戳确定，不依赖任何价格数据，因此不做 z-score。
F. Phase 3：微观信号 × 市场体制的二阶交互（``z_inter_*``）。两个**已经因果
   标准化**的 z 因子相乘，再做一次同样的 30 天因果 z-score（shift(1)、±5 截断）：
   - ``inter_mom_volratio`` = z_mom_15m × z_volratio_rv_4_96：短期波动率扩张时，
     15 分钟动量从"反转"转向"顺势"的条件效应
   - ``inter_clpos_trend``  = z_clpos × z_ema_dev_96：收盘极值在中期趋势偏离下的方向
   - ``inter_body_vsurp``   = z_body × z_vsurp_96：放量突破 vs 缩量假突破
   - ``inter_rev_regime``   = z_mom_30m × z_mom_24h：短长周期动量共振 vs 背离
   - ``inter_funding_vsurp`` = z_vsurp_96 × cal_funding_cos：结算前后的成交量潮汐
   - ``inter_funding_clpos`` = z_clpos × cal_funding_cos：结算前后的收盘位置效应

因子精简（Phase 3）不在本文件中完成：本文件只做**不看标签**的特征计算；
用到 Target 的筛选逻辑放在 ``selection.py``，并且只使用第一个 CV 验证块之前的数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gemini_idea.config import BARS_PER_DAY

EPS = 1e-8
Z_WINDOW = 30 * BARS_PER_DAY     # 因果 z-score 回看窗口：30 天
Z_MIN_PERIODS = 7 * BARS_PER_DAY
Z_CLIP = 5.0

FUNDING_PERIOD_MIN = 8 * 60      # 资金费率结算周期：8 小时

HORIZONS = {"15m": 1, "30m": 2, "1h": 4, "4h": 16, "12h": 48, "24h": 96, "7d": 672}
VOL_WINDOWS = [16, 96, 672]       # 4h / 1d / 7d


# ---------------------------------------------------------------------------
# 基础算子（全部只看过去）
# ---------------------------------------------------------------------------
def _roll(x: pd.Series, w: int, minp: int | None = None):
    return x.rolling(w, min_periods=minp if minp is not None else max(2, w // 2))


def _wilder_rsi_dev(r: pd.Series, n: int) -> pd.Series:
    up = r.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-r).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * up / (up + dn + EPS) - 50


def causal_zscore(raw: pd.DataFrame, window: int = Z_WINDOW, min_periods: int = Z_MIN_PERIODS,
                  clip: float = Z_CLIP) -> pd.DataFrame:
    """因果滚动 z-score：统计量只来自 [t−W, t−1]，不含当前行。"""
    roll = raw.rolling(window, min_periods=min_periods)
    mu = roll.mean().shift(1)
    sd = roll.std().shift(1)
    z = (raw - mu) / sd
    z = z.replace([np.inf, -np.inf], np.nan).clip(-clip, clip)
    z.columns = [f"z_{c}" for c in raw.columns]
    return z


# ---------------------------------------------------------------------------
# 原始因子
# ---------------------------------------------------------------------------
def raw_alphas(df: pd.DataFrame) -> pd.DataFrame:
    """由 OHLCV 计算全部原始（未标准化）无量纲因子。"""
    o, h, l, c, v = (df[k].astype("float64") for k in ["Open", "High", "Low", "Close", "Volume"])
    lc = np.log(c)
    r = lc.diff()                               # 当前 K 线收益 ln(C_t / C_{t-1})
    f: dict[str, pd.Series] = {}

    # ---------------- A. 动量与反转 ----------------
    rv = {w: _roll(r, w).std() for w in [4, 16, 96, 672]}
    for name, w in HORIZONS.items():
        mom = lc - lc.shift(w)
        f[f"mom_{name}"] = mom
        f[f"acc_{name}"] = mom - mom.shift(w)
    for k in (1, 2):
        f[f"ret_lag{k}"] = r.shift(k)
    for n in (14, 56, 96):
        f[f"rsi_dev_{n}"] = _wilder_rsi_dev(r, n)
    for n in (16, 96, 672):
        f[f"ema_dev_{n}"] = lc - lc.ewm(span=n, adjust=False).mean()
    for name, w in [("1h", 4), ("4h", 16), ("24h", 96)]:
        sig = rv[max(w, 16)]                    # 短窗口用 16 根估计 σ，避免 σ≈0
        f[f"vnmom_{name}"] = (lc - lc.shift(w)) / (sig * np.sqrt(w) + EPS)

    # ---------------- B. 波动率聚集 ----------------
    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    gk_bar = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    pk_bar = log_hl ** 2 / (4 * np.log(2))
    gk, pk = {}, {}
    for w in VOL_WINDOWS:
        gk[w] = np.sqrt(_roll(gk_bar, w).mean().clip(lower=0))
        pk[w] = np.sqrt(_roll(pk_bar, w).mean())
        f[f"gk_{w}"] = np.log(gk[w] + EPS)      # 取对数：波动率是右偏的乘性变量
        f[f"park_{w}"] = np.log(pk[w] + EPS)
    for w in (16, 96, 672):
        f[f"rv_{w}"] = np.log(rv[w] + EPS)
    hl_ratio = (h - l) / c
    f["hl_ratio"] = hl_ratio
    f["hl_ratio_ewm16"] = hl_ratio.ewm(halflife=16, adjust=False).mean()
    f["volratio_gk_16_672"] = np.log((gk[16] + EPS) / (gk[672] + EPS))   # 4h / 7d
    f["volratio_gk_96_672"] = np.log((gk[96] + EPS) / (gk[672] + EPS))   # 1d / 7d
    f["volratio_rv_4_96"] = np.log((rv[4] + EPS) / (rv[96] + EPS))       # 1h / 1d
    f["volratio_rv_16_672"] = np.log((rv[16] + EPS) / (rv[672] + EPS))   # 4h / 7d

    # ---------------- C. K 线微观结构 ----------------
    rng = h - l + EPS
    body = (c - o) / rng
    upper = (h - np.maximum(o, c)) / rng
    lower = (np.minimum(o, c) - l) / rng
    clpos = (c - l) / rng - 0.5
    for name, s in [("body", body), ("upper", upper), ("lower", lower), ("clpos", clpos)]:
        f[name] = s
        for hl in (4, 16):
            f[f"{name}_ewm{hl}"] = s.ewm(halflife=hl, adjust=False).mean()
    f["shadow_imb_ewm16"] = (lower - upper).ewm(halflife=16, adjust=False).mean()

    # ---------------- D. 量价与流动性 ----------------
    lv = np.log1p(v)
    dlv = lv.diff()
    for w in (1, 4, 96):
        f[f"dlogv_{w}"] = lv - lv.shift(w)
    for w in (96, 672):
        f[f"vsurp_{w}"] = lv - _roll(lv, w).mean()
    for w in (16, 96):
        f[f"corr_cv_{w}"] = _roll(c, w).corr(v)
        f[f"corr_rv_{w}"] = _roll(r, w).corr(dlv)
    f["corr_absr_v_96"] = _roll(r.abs(), 96).corr(lv)
    amihud_bar = r.abs() / (v * c + EPS)
    for w in (16, 96, 672):
        f[f"amihud_{w}"] = np.log(_roll(amihud_bar, w).mean() + 1e-15)
    sv = np.sign(r) * v
    for w in (16, 96):
        f[f"vdir_{w}"] = _roll(sv, w).sum() / (_roll(v, w).sum() + EPS)

    out = pd.DataFrame(f, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan)


def calendar_features(ts: pd.Series) -> pd.DataFrame:
    ts = pd.to_datetime(ts)
    minute_of_day = ts.dt.hour * 60 + ts.dt.minute
    dow = ts.dt.dayofweek
    funding_phase = (minute_of_day % FUNDING_PERIOD_MIN) / FUNDING_PERIOD_MIN   # 0 = 00:00/08:00/16:00
    return pd.DataFrame({
        "cal_tod_sin": np.sin(2 * np.pi * minute_of_day / 1440),
        "cal_tod_cos": np.cos(2 * np.pi * minute_of_day / 1440),
        "cal_dow_sin": np.sin(2 * np.pi * dow / 7),
        "cal_dow_cos": np.cos(2 * np.pi * dow / 7),
        "cal_funding_sin": np.sin(2 * np.pi * funding_phase),
        "cal_funding_cos": np.cos(2 * np.pi * funding_phase),
    }, index=ts.index)


def interaction_features(z: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Phase 3：6 个"微观信号 × 市场体制"交互因子。

    输入 z 是已经因果标准化的因子（只用 ≤ t 的数据），乘积仍是因果的；再做一次
    30 天因果 z-score（统计量 shift(1)，常数 ±5 截断）使其局部平稳。
    """
    raw = pd.DataFrame({
        "inter_mom_volratio": z["z_mom_15m"] * z["z_volratio_rv_4_96"],
        "inter_clpos_trend": z["z_clpos"] * z["z_ema_dev_96"],
        "inter_body_vsurp": z["z_body"] * z["z_vsurp_96"],
        "inter_rev_regime": z["z_mom_30m"] * z["z_mom_24h"],
        "inter_funding_vsurp": z["z_vsurp_96"] * cal["cal_funding_cos"],
        "inter_funding_clpos": z["z_clpos"] * cal["cal_funding_cos"],
    }, index=z.index)
    return causal_zscore(raw)


def aux_columns(df: pd.DataFrame) -> pd.DataFrame:
    """非特征的辅助列（Module 3/4 可用于波动率归一化目标或样本加权），同样因果。"""
    r = np.log(df["Close"].astype("float64")).diff()
    sigma = np.sqrt((r ** 2).ewm(halflife=BARS_PER_DAY, adjust=False).mean())
    return pd.DataFrame({"aux_sigma_ewm1d": sigma}, index=df.index)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """完整特征管线：OHLCV（已按时间升序拼接）→ 特征表。

    返回 (特征表, 全部候选特征列名)。特征表与 df 行对齐，额外含 aux_* 辅助列。
    实际进入模型的子集由 selection.py 决定（见 outputs/gemini/feature_cols.json）。
    """
    raw = raw_alphas(df)
    z = causal_zscore(raw)
    cal = calendar_features(df["Timestamp"])
    inter = interaction_features(z, cal)
    feats = pd.concat([z, inter, cal], axis=1).astype("float32")
    feature_cols = list(feats.columns)
    feats = pd.concat([feats, aux_columns(df).astype("float32")], axis=1)
    return feats, feature_cols
