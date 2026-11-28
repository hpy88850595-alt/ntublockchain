"""指数平滑 (ES) 与波动率归一 (VN) 因子 + 波动率归一化目标。

全部因果：行 T 只用 T 及之前的 K 线。
- sigma(T)：15 分钟收益平方的 EWM（半衰期 96 根 = 1 天）开方，作为归一化尺度。
- VN 因子：多周期收益 / (sigma * sqrt(w))，均线偏离 / (sigma * sqrt(w))，EMA 交叉 / sigma。
- ES 因子：若干噪声较大的单根因子做 EWM 平滑（半衰期 4 / 16 / 96 根）。
- VN 目标：z = Target / sigma；模型预测 z，输出时乘 sigma^p（p 在验证中选择）。
"""
import numpy as np
import pandas as pd

EPS = 1e-12
SIGMA_HL = 96
SIGMA_FLOOR = 1e-4
ES_SOURCES = ["ret_lag0", "body", "close_pos", "signed_logvol", "volz_96", "ret_over_vol96", "ret_x_range", "hl_range"]
ES_HALFLIVES = [4, 16, 96]


def sigma(df):
    r = np.log(df["Close"].astype(float)).diff()
    s = np.sqrt((r ** 2).ewm(halflife=SIGMA_HL, adjust=False, min_periods=20).mean())
    # 预热期（前 20 根）没有足够历史：用固定下限 SIGMA_FLOOR，而不是向后填充（bfill 会用到未来值）
    s = s.clip(lower=SIGMA_FLOOR)
    return s.where(s.notna(), SIGMA_FLOOR).astype(np.float64)


def es_vn_features(df, base):
    """base：features.base_features 的输出（同索引）。返回 38 个新因子。"""
    lc = np.log(df["Close"].astype(float))
    sg = sigma(df)
    f = {}
    # VN：收益 (7)
    for w in [1, 2, 4, 8, 16, 32, 96]:
        f[f"vn_ret_{w}"] = (lc - lc.shift(w)) / (sg * np.sqrt(w))
    # VN：均线偏离 (4)
    for w in [8, 32, 96, 672]:
        f[f"vn_dev_sma_{w}"] = (lc - lc.rolling(w, min_periods=2).mean()) / (sg * np.sqrt(w))
    # VN：EMA 交叉 (3)
    ema = {w: lc.ewm(span=w, adjust=False).mean() for w in [8, 32, 96, 192, 672]}
    f["vn_ema_8_32"] = (ema[8] - ema[32]) / sg
    f["vn_ema_32_192"] = (ema[32] - ema[192]) / sg
    f["vn_ema_96_672"] = (ema[96] - ema[672]) / sg
    # ES：平滑 (8 × 3 = 24)
    for c in ES_SOURCES:
        x = base[c].astype(float)
        if c in ("ret_lag0", "body", "hl_range", "ret_x_range"):
            x = x / sg  # 先归一再平滑
        for hl in ES_HALFLIVES:
            f[f"es_{c}_{hl}"] = x.ewm(halflife=hl, adjust=False).mean()
    out = pd.DataFrame(f, index=df.index)
    assert out.shape[1] == 38, out.shape
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
