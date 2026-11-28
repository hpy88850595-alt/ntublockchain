"""置换重要性（在验证折上，对最终流水线的 Pearson）。

每折 k（0–23）：按 fresh_cv 设定重训 A3 三个模型（训练截至该折开始）：
  lgb_esvn 3 种子；cat_full、cat_esvn 各 1 种子（省时间）。
最终流水线：各模型 z 预测折内按标准差归一 → 等权平均 → 再归一 → × min(park96, 2×30天中位数)^3
          → × 周末权重（walk-forward，同 segment_weight；第 0–5 折为 1）。
单因子：在该折验证集内随机打乱一列（多个模型共用的列同步打乱），重要性 = 原 Pearson − 打乱后 Pearson。
分组：同时打乱一组列。另报告 z 空间（不乘 σ、不加周末权重）的结果。
输出 results/perm_importance.csv / perm_groups.csv / perm_importance.md / perm_importance.png
"""
import json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.fresh_cv import load, feature_sets, time_weights, fold_start, EMBARGO, FOLD_DAYS
from btc_model.postproc import load_preds, sigma_table, fold_corr, fold_std_norm, COMBOS
from btc_model.segment_weight import MIN_HIST

N_FOLDS = 24
rng = np.random.default_rng(0)


def family(c):
    if c.startswith("hmm_"):
        return "HMM 状态"
    if c.startswith(("1h_", "4h_", "1d_")):
        return "多周期 MTF"
    if c.startswith("es_"):
        return "指数平滑 ES"
    if c.startswith("vn_"):
        return "波动率归一 VN"
    return "基础因子"


def groups(cols):
    base = [c for c in cols if family(c) == "基础因子"]
    G = {
        "基础：收益滞后 ret_lag*": [c for c in base if c.startswith("ret_lag")],
        "基础：累计收益 ret_*/zret_*": [c for c in base if (c.startswith("ret_") and not c.startswith("ret_lag")) or c.startswith("zret_")],
        "基础：K线形态 (close_pos/影线/body/range)": [c for c in base if c.startswith(("close_pos", "upper_shadow", "lower_shadow", "body", "hl_range", "range_pos"))],
        "基础：波动率 vol/park/volratio": [c for c in base if c.startswith(("vol_", "park_", "volratio"))],
        "基础：成交量与流动性": [c for c in base if c.startswith(("logvol", "volz", "volume_ratio", "signed_logvol", "dollarvol", "amihud", "zero_vol"))],
        "基础：均线/EMA/MACD/布林/RSI": [c for c in base if c.startswith(("dev_sma", "ema_", "macd", "boll", "rsi"))],
        "基础：高低点距离": [c for c in base if c.startswith("dist_")],
        "基础：自相关/偏度/峰度": [c for c in base if c.startswith(("autocorr", "skew", "kurt"))],
        "基础：时间 (hour/dow/minute)": [c for c in base if c.startswith(("hour", "dow", "minute"))],
        "基础：反转相关": [c for c in base if c in ("abs_ret", "ret_over_vol96", "ret_x_range")],
        "多周期 MTF（全部）": [c for c in cols if family(c) == "多周期 MTF"],
        "HMM 状态（全部）": [c for c in cols if family(c) == "HMM 状态"],
        "指数平滑 ES（全部）": [c for c in cols if family(c) == "指数平滑 ES"],
        "波动率归一 VN（全部）": [c for c in cols if family(c) == "波动率归一 VN"],
        "ES + VN（全部新因子）": [c for c in cols if family(c) in ("指数平滑 ES", "波动率归一 VN")],
    }
    covered = set(sum(G.values(), []))
    left = [c for c in base if c not in covered]
    assert not left, left
    return G


def train(Xtr, ytr, wtr, algo, seeds):
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    s = ytr.std()
    ms = []
    for seed in range(seeds):
        if algo == "lgb":
            params = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                          feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                          seed=seed, num_threads=4)
            ms.append(lgb.train(params, lgb.Dataset(Xtr, ytr / s, weight=wtr), num_boost_round=200))
        else:
            m = CatBoostRegressor(loss_function="Huber:delta=1.0", iterations=400, learning_rate=0.05, depth=6,
                                  l2_leaf_reg=10, random_seed=seed, verbose=0, thread_count=4)
            m.fit(Xtr, ytr / s, sample_weight=wtr)
            ms.append(m)
    return lambda X: np.mean([m.predict(X) for m in ms], axis=0)


def main():
    cfg = json.load(open("results/postproc_selected.json"))
    d = load()
    cols = [c for c in d.columns if c not in {"Timestamp", "Target", "is_test", "sigma"}]
    sets = feature_sets(cols)
    S = sigma_table()
    sgm = S.set_index("Timestamp")
    G = groups(cols)
    SPEC = [("lgb_esvn", "lgb", sets["base_esvn"], True, 3),
            ("cat_full", "cat", sets["full"], False, 1),
            ("cat_esvn", "cat", sets["all"], True, 1)]

    # 周末 walk-forward 权重（与 segment_weight 相同，用已保存的样本外预测估计）
    W, _ = load_preds()
    f = W.fold.values
    for m in COMBOS["all5"]:
        W[m] = fold_std_norm(W[m].values, f)
    z0 = fold_std_norm(W[COMBOS[cfg["combo"]]].mean(axis=1).values, f)
    wk = (W.Timestamp.dt.dayofweek >= 5).values
    yW = W.y.fillna(0).values
    seg = {lv: fold_corr(z0[wk == lv], yW[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
    overall = fold_corr(z0, yW, f)[:24]
    lam = json.load(open("results/segment_selected.json"))["lam"]

    def wk_weight(k, is_wk):
        if k < MIN_HIST:
            return np.ones(len(is_wk))
        w = np.ones(len(is_wk))
        for lv in (False, True):
            r = np.nanmean(seg[lv][:k]) / np.mean(overall[:k])
            w[is_wk == lv] = np.clip(1 + lam * (r - 1), 0.5, 2.0)
        return np.clip(w, 0.5, 2.0)

    lab = d.Target.notna() & ~d.is_test
    ts = d.Timestamp
    res_f, res_g = [], []
    for k in range(N_FOLDS):
        t0 = time.time()
        vs = fold_start(k)
        tr = (lab & (ts < vs - EMBARGO)).values
        va = ((ts >= vs) & (ts < vs + pd.Timedelta(days=FOLD_DAYS))).values
        y = d.Target.values
        sg96 = d.sigma.values
        w = time_weights(ts[tr], vs)
        preds = {}
        for name, algo, fs, vn, seeds in SPEC:
            ytr = np.clip(y[tr] / sg96[tr], -10, 10) if vn else y[tr]
            preds[name] = (train(d.loc[tr, fs].values, ytr, w, algo, seeds), fs, vn)
        V = d.loc[va, cols].reset_index(drop=True)
        yv = y[va]
        sv = sg96[va]
        tsv = ts[va].reset_index(drop=True)
        park = sgm.loc[tsv, cfg["sigma"]].values
        med = sgm.loc[tsv, f"{cfg['sigma']}_med30"].values
        sg_eff = np.minimum(park, cfg["cap"] * med) ** cfg["p"]
        wkw = wk_weight(k, (tsv.dt.dayofweek >= 5).values)

        def score(Vx):
            zs = []
            for name, (pr, fs, vn) in preds.items():
                p = pr(Vx[fs].values)
                p = p if vn else p / sv
                zs.append(p / p.std())
            z = np.mean(zs, axis=0)
            z = z / z.std()
            return np.corrcoef(z * sg_eff * wkw, yv)[0, 1], np.corrcoef(z, yv)[0, 1]

        b_pipe, b_z = score(V)
        for c in cols:
            Vp = V.copy()
            Vp[c] = rng.permutation(Vp[c].values)
            p_pipe, p_z = score(Vp)
            res_f.append(dict(fold=k, feature=c, d_pipe=b_pipe - p_pipe, d_z=b_z - p_z))
        for gname, gcols in G.items():
            Vp = V.copy()
            idx = rng.permutation(len(Vp))  # 组内同一置换，保留组内相关结构
            Vp[gcols] = Vp[gcols].values[idx]
            p_pipe, p_z = score(Vp)
            res_g.append(dict(fold=k, group=gname, n=len(gcols), d_pipe=b_pipe - p_pipe, d_z=b_z - p_z))
        res_f.append(dict(fold=k, feature="__base__", d_pipe=b_pipe, d_z=b_z))
        print(f"fold {k:2d} {vs.date()} base pipe={b_pipe:+.4f} z={b_z:+.4f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(res_f).to_parquet("outputs/perm_feature_raw.parquet")
        pd.DataFrame(res_g).to_parquet("outputs/perm_group_raw.parquet")


if __name__ == "__main__":
    main()
