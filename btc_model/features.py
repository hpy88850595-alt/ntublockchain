"""因子构建：87 个基础因子 + 27 个多周期 (MTF) 因子 + 4 个因果 HMM 状态因子 = 118。

约定：每行时间戳 T 是 15 分钟 K 线的开盘时间，该行因子只用 T 及之前的 K 线（含 T 的收盘价）。
Target(T) = log(Close[T+1] / Close[T])。
"""
import numpy as np
import pandas as pd

EPS = 1e-12


def load_ohlcv(train_path, test_path=None):
    tr = pd.read_csv(train_path, parse_dates=["Timestamp"])
    df = tr
    if test_path is not None:
        te = pd.read_csv(test_path, parse_dates=["Timestamp"])
        te["Target"] = np.nan
        df = pd.concat([tr, te], ignore_index=True)
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df


def _rsi(r, w):
    up = r.clip(lower=0).ewm(alpha=1 / w, adjust=False).mean()
    dn = (-r).clip(lower=0).ewm(alpha=1 / w, adjust=False).mean()
    return up / (up + dn + EPS) - 0.5


def base_features(df):
    """87 个基础因子。"""
    o, h, l, c, v = (df[k].astype(float) for k in ["Open", "High", "Low", "Close", "Volume"])
    lc = np.log(c)
    r = lc.diff()
    f = {}
    # 1) 收益率滞后 lag0..7  (8)
    for k in range(8):
        f[f"ret_lag{k}"] = r.shift(k)
    # 2) 累计收益 (8)
    for w in [2, 4, 8, 16, 32, 96, 192, 672]:
        f[f"ret_{w}"] = lc - lc.shift(w)
    # 3) 波动率 (7)
    vol = {}
    for w in [4, 8, 16, 32, 96, 192, 672]:
        vol[w] = r.rolling(w, min_periods=max(2, w // 2)).std()
        f[f"vol_{w}"] = vol[w]
    # 4) 波动率标准化收益 (4)
    for w in [4, 16, 96, 672]:
        f[f"zret_{w}"] = (lc - lc.shift(w)) / (vol[max(w, 16) if w < 16 else w] * np.sqrt(w) + EPS)
    # 5) 波动率比 (3)
    f["volratio_16_96"] = vol[16] / (vol[96] + EPS)
    f["volratio_4_32"] = vol[4] / (vol[32] + EPS)
    f["volratio_96_672"] = vol[96] / (vol[672] + EPS)
    # 6) Parkinson 波动率 (3)
    hl2 = np.log(h / l) ** 2
    for w in [4, 16, 96]:
        f[f"park_{w}"] = np.sqrt(hl2.rolling(w, min_periods=2).mean() / (4 * np.log(2)))
    # 7) K 线形态 (5) + 滞后 (4)
    rng = np.log(h / l)
    f["hl_range"] = rng
    f["body"] = np.log(c / o)
    f["upper_shadow"] = np.log(h / np.maximum(o, c))
    f["lower_shadow"] = np.log(np.minimum(o, c) / l)
    cpos = ((c - l) / (h - l + EPS)).where(h > l, 0.5) - 0.5
    f["close_pos"] = cpos
    for k in [1, 2]:
        f[f"hl_range_lag{k}"] = rng.shift(k)
        f[f"close_pos_lag{k}"] = cpos.shift(k)
    # 8) 成交量 (7)
    lv = np.log1p(v)
    f["logvol"] = lv
    for w in [16, 96, 672]:
        m = lv.rolling(w, min_periods=2).mean()
        s = lv.rolling(w, min_periods=2).std()
        f[f"volz_{w}"] = (lv - m) / (s + EPS)
    f["volume_ratio_96"] = v / (v.rolling(96, min_periods=2).mean() + EPS)
    f["signed_logvol"] = np.sign(r) * lv
    ldv = np.log1p(v * c)
    f["dollarvol_z96"] = (ldv - ldv.rolling(96, min_periods=2).mean()) / (ldv.rolling(96, min_periods=2).std() + EPS)
    # 9) 价格相对均线 (6)
    for w in [8, 16, 32, 96, 192, 672]:
        f[f"dev_sma_{w}"] = lc - lc.rolling(w, min_periods=2).mean()
    # 10) EMA 交叉 (3)
    ema = {w: lc.ewm(span=w, adjust=False).mean() for w in [8, 12, 26, 32, 96, 192, 672]}
    f["ema_8_32"] = ema[8] - ema[32]
    f["ema_32_192"] = ema[32] - ema[192]
    f["ema_96_672"] = ema[96] - ema[672]
    # 11) RSI (3)
    for w in [6, 14, 48]:
        f[f"rsi_{w}"] = _rsi(r, w)
    # 12) 布林 z (2)
    for w in [20, 96]:
        m = c.rolling(w, min_periods=2).mean()
        s = c.rolling(w, min_periods=2).std()
        f[f"boll_z_{w}"] = (c - m) / (s + EPS)
    # 13) 距滚动高低点 (6) + 区间位置 (2)
    for w in [16, 96, 672]:
        mx = h.rolling(w, min_periods=1).max()
        mn = l.rolling(w, min_periods=1).min()
        f[f"dist_max_{w}"] = np.log(c / mx)
        f[f"dist_min_{w}"] = np.log(c / mn)
        if w in (16, 96):
            f[f"range_pos_{w}"] = (c - mn) / (mx - mn + EPS) - 0.5
    # 14) 自相关、偏度、峰度 (4)
    rl = r.shift(1)
    for w in [96, 672]:
        f[f"autocorr_{w}"] = r.rolling(w, min_periods=w // 2).corr(rl)
    f["skew_96"] = r.rolling(96, min_periods=48).skew()
    f["kurt_96"] = r.rolling(96, min_periods=48).kurt()
    # 15) 时间 (5)
    ts = df["Timestamp"]
    hr = ts.dt.hour + ts.dt.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    dw = ts.dt.dayofweek + hr / 24
    f["dow_sin"] = np.sin(2 * np.pi * dw / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dw / 7)
    f["minute"] = ts.dt.minute / 15
    # 16) 零成交量计数 (1)
    f["zero_vol_96"] = (v <= 0).astype(float).rolling(96, min_periods=1).sum()
    # 17) 反转相关 (3)
    f["abs_ret"] = r.abs()
    f["ret_over_vol96"] = r / (vol[96] + EPS)
    f["ret_x_range"] = np.sign(r) * rng
    # 18) MACD (2)
    macd = ema[12] - ema[26]
    f["macd"] = macd
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    # 19) Amihud 非流动性 (1)
    f["amihud_96"] = np.log1p((r.abs() / (v * c + 1.0)).rolling(96, min_periods=2).mean() * 1e9)
    out = pd.DataFrame(f, index=df.index)
    assert out.shape[1] == 87, out.shape
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def mtf_features(df):
    """27 个多周期因子：1h / 4h / 1d，各 9 个。只使用已完成的大周期 K 线，外加当前未完成 K 线的部分收益。"""
    ts = df["Timestamp"]
    lc_full = np.log(df["Close"].astype(float))
    out = {}
    for name, freq in [("1h", "1h"), ("4h", "4h"), ("1d", "1D")]:
        key = ts.dt.floor(freq)
        g = df.groupby(key)
        bars = pd.DataFrame({
            "o": g["Open"].first(), "h": g["High"].max(), "l": g["Low"].min(),
            "c": g["Close"].last(), "v": g["Volume"].sum(), "n": g.size(),
        })
        lc = np.log(bars["c"])
        r = lc.diff()
        feat = pd.DataFrame(index=bars.index)
        feat[f"{name}_ret_l1"] = r
        feat[f"{name}_ret_l2"] = r.shift(1)
        feat[f"{name}_ret_l3"] = r.shift(2)
        feat[f"{name}_vol20"] = r.rolling(20, min_periods=5).std()
        feat[f"{name}_rsi14"] = _rsi(r, 14)
        feat[f"{name}_dev_ema20"] = lc - lc.ewm(span=20, adjust=False).mean()
        feat[f"{name}_range"] = np.log(bars["h"] / bars["l"])
        lv = np.log1p(bars["v"])
        feat[f"{name}_volz20"] = (lv - lv.rolling(20, min_periods=5).mean()) / (lv.rolling(20, min_periods=5).std() + EPS)
        # 已完成大周期 K 线：在下一个大周期开始的行才可见 → 映射到 key 的上一根
        prev_key = key - pd.Timedelta(freq)
        mapped = feat.reindex(prev_key.values)
        mapped.index = df.index
        # 若当前 15m K 线恰好是大周期最后一根，则本根完成后（收盘）已可见当前大周期，
        # 为简单与安全统一用上一根已完成的大周期。
        for col in feat.columns:
            out[col] = mapped[col].values
        # 当前大周期内的部分收益（从大周期开盘到当前收盘）
        first_open = g["Open"].transform("first")
        out[f"{name}_partial_ret"] = (lc_full - np.log(first_open.astype(float))).values
    res = pd.DataFrame(out, index=df.index)
    assert res.shape[1] == 27, res.shape
    return res.replace([np.inf, -np.inf], np.nan).astype(np.float32)


# ---------------------------------------------------------------- HMM
def _hmm_obs(df):
    lc = np.log(df["Close"].astype(float))
    r = lc.diff()
    r4 = lc - lc.shift(4)
    lv16 = np.log(r.rolling(16, min_periods=8).std() + 1e-6)
    obs = pd.DataFrame({"r4": r4 * 100, "lv16": lv16}).fillna(0.0)
    return obs.values


def fit_hmm(df, fit_end, fit_start="2018-01-01", n_states=3, seed=0):
    """在 [fit_start, fit_end) 上拟合高斯 HMM（hmmlearn），返回参数。fit_end 必须早于所有验证期。"""
    from hmmlearn.hmm import GaussianHMM
    obs = _hmm_obs(df)
    m = ((df["Timestamp"] >= fit_start) & (df["Timestamp"] < fit_end)).values
    X = obs[m][::2]  # 降采样加速
    hmm = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=100, random_state=seed)
    hmm.fit(X)
    # 按 lv16 均值排序，状态 0 = 低波动
    order = np.argsort(hmm.means_[:, 1])
    return dict(startprob=hmm.startprob_[order], transmat=hmm.transmat_[np.ix_(order, order)],
                means=hmm.means_[order], covars=hmm.covars_[order])


def hmm_filter(df, params):
    """因果前向滤波：p(s_t | x_1..x_t)。返回 4 个因子：3 个状态概率 + 期望波动状态。"""
    from scipy.stats import multivariate_normal
    obs = _hmm_obs(df)
    K = len(params["means"])
    logb = np.column_stack([multivariate_normal(params["means"][k], params["covars"][k]).logpdf(obs) for k in range(K)])
    A = params["transmat"]
    alpha = np.empty_like(logb)
    p = params["startprob"]
    for t in range(len(obs)):
        if t > 0:
            p = alpha[t - 1] @ A
        lb = logb[t] - logb[t].max()
        a = p * np.exp(lb)
        alpha[t] = a / a.sum()
    res = pd.DataFrame({f"hmm_p{k}": alpha[:, k] for k in range(K)}, index=df.index)
    res["hmm_state_exp"] = alpha @ np.arange(K)
    return res.astype(np.float32)


def build_all(df, hmm_params):
    b = base_features(df)
    m = mtf_features(df)
    hm = hmm_filter(df, hmm_params)
    return b, m, hm
