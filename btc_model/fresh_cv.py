"""新鲜度对齐的滚动验证：24 个 30 天折，每折训练截至该折开始（与测试期一致：测试 30 天，模型训练到测试开始）。

同一个模型还会预测其后第 2、3 个 30 天窗口（模型"年龄" 1 / 2 个月），用来量化模型过期的损失，
相当于旧的 90 天折方案，无需额外训练。
第 24 折 = 测试期（全量训练）。

每折结果写入 outputs/fresh/fold_XX.parquet，可断点续跑。
用法: python btc_model/fresh_cv.py [--folds 0-24]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.features import load_ohlcv, base_features, mtf_features, fit_hmm, hmm_filter
from btc_model.es_vn import es_vn_features, sigma

TRAIN_START = "2018-01-01"
TEST_START = pd.Timestamp("2026-10-16 03:15")
N_FOLDS, FOLD_DAYS, MAX_AGE = 24, 30, 2
EMBARGO = pd.Timedelta("1h")
HALF_LIFE_DAYS = 365
HMM_FIT_END = "2024-01-01"   # 早于第一个验证折 (2024-10)
OUT = "outputs"


def fold_start(k):
    return TEST_START - pd.Timedelta(days=FOLD_DAYS * (N_FOLDS - k))


def load(cache=f"{OUT}/features_esvn.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = load_ohlcv("data/train.csv", "test.csv")
    df = df[df.Timestamp >= "2017-01-01"].reset_index(drop=True)
    params = fit_hmm(df, fit_end=HMM_FIT_END)
    b = base_features(df)
    parts = [df[["Timestamp", "Target"]], b, mtf_features(df), hmm_filter(df, params), es_vn_features(df, b)]
    out = pd.concat(parts, axis=1)
    out["sigma"] = sigma(df).values
    out["is_test"] = (df.Timestamp >= TEST_START).values
    out = out[out.Timestamp >= TRAIN_START].reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(cache)
    return out


def feature_sets(cols):
    base = cols[:87]
    full = cols[:118]
    esvn = cols[118:156]
    return {"base": base, "full": full, "base_esvn": base + esvn, "all": full + esvn}


# name: (算法, 因子集, 目标是否波动率归一, 参数)
MODELS = {
    "lgb_esvn": ("lgb", "base_esvn", True, dict(iters=200, seeds=3)),
    "cat_base": ("cat", "base", False, dict(iters=400, seeds=1)),
    "cat_full": ("cat", "full", False, dict(iters=400, seeds=1)),
    "cat_esvn": ("cat", "all", True, dict(iters=400, seeds=1)),
    "ridge_esvn": ("ridge", "base_esvn", True, dict(alpha=3000.0)),
    # 方案 B：近期窗口模型（只在指定 --models 时训练）
    "lgb_esvn_w1y": ("lgb", "base_esvn", True, dict(iters=200, seeds=3, window_days=365)),
    "lgb_esvn_w2y": ("lgb", "base_esvn", True, dict(iters=200, seeds=3, window_days=730)),
    "cat_full_w1y": ("cat", "full", False, dict(iters=400, seeds=1, window_days=365)),
    "cat_full_w2y": ("cat", "full", False, dict(iters=400, seeds=1, window_days=730)),
    "cat_esvn_w1y": ("cat", "all", True, dict(iters=400, seeds=1, window_days=365)),
    "cat_esvn_w2y": ("cat", "all", True, dict(iters=400, seeds=1, window_days=730)),
}
DEFAULT_MODELS = ["lgb_esvn", "cat_base", "cat_full", "cat_esvn", "ridge_esvn"]


def time_weights(ts, end):
    age = (end - ts).dt.total_seconds().values / 86400
    return np.power(0.5, age / HALF_LIFE_DAYS)


def fit_predict(algo, Xtr, ytr, wtr, Xtes, hp, keep=None):
    """keep：可选列表，传入时把训练好的模型（及目标缩放 s）追加进去，供保存 model.pkl。"""
    s = ytr.std()
    yz = ytr / s
    if algo == "lgb":
        import lightgbm as lgb
        out = [np.zeros(len(x)) for x in Xtes]
        for seed in range(hp.get("seed_offset", 0), hp.get("seed_offset", 0) + hp["seeds"]):
            params = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=31,
                          min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7,
                          bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=seed, num_threads=4)
            bst = lgb.train(params, lgb.Dataset(Xtr, yz, weight=wtr), num_boost_round=hp["iters"])
            if keep is not None:
                keep.append(dict(algo="lgb", seed=seed, model_str=bst.model_to_string(), target_scale=s))
            for i, x in enumerate(Xtes):
                out[i] += bst.predict(x) / hp["seeds"]
    elif algo == "cat":
        from catboost import CatBoostRegressor
        out = [np.zeros(len(x)) for x in Xtes]
        for seed in range(hp.get("seed_offset", 0), hp.get("seed_offset", 0) + hp["seeds"]):
            m = CatBoostRegressor(loss_function="Huber:delta=1.0", iterations=hp["iters"], learning_rate=0.05,
                                  depth=6, l2_leaf_reg=10, random_seed=seed, verbose=0, thread_count=4)
            m.fit(Xtr, yz, sample_weight=wtr)
            if keep is not None:
                keep.append(dict(algo="cat", seed=seed, model=m, target_scale=s))
            for i, x in enumerate(Xtes):
                out[i] += m.predict(x) / hp["seeds"]
    else:  # ridge：训练集分位数截尾 + 标准化，NaN → 0
        from sklearn.linear_model import Ridge
        lo, hi = np.nanquantile(Xtr, 0.01, axis=0), np.nanquantile(Xtr, 0.99, axis=0)
        def prep(x, mu=None, sd=None):
            x = np.clip(x, lo, hi)
            if mu is None:
                mu, sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-9
            return np.nan_to_num((x - mu) / sd), mu, sd
        Z, mu, sd = prep(Xtr)
        m = Ridge(alpha=hp["alpha"]).fit(Z, np.clip(yz, -5, 5), sample_weight=wtr)
        out = [m.predict(prep(x, mu, sd)[0]) for x in Xtes]
    return [o * s for o in out]


def run_fold(d, k, sets, models=MODELS, keep=None):
    """keep：可选 dict，传入时 keep[模型名] = 该折训练的模型列表（见 fit_predict）。"""
    lab = d.Target.notna() & ~d.is_test
    ts = d.Timestamp
    vs = fold_start(k)
    tr = (lab & (ts < vs - EMBARGO)).values
    evals = []  # (age, mask)
    for age in range(MAX_AGE + 1):
        if k == N_FOLDS and age > 0:
            break
        s = fold_start(k + age)
        if k + age > N_FOLDS:
            break
        m = (d.is_test if k + age == N_FOLDS else ((ts >= s) & (ts < s + pd.Timedelta(days=FOLD_DAYS)))).values
        evals.append((age, m))
    sg = d.sigma.values
    y = d.Target.values
    w = time_weights(ts[tr], vs)
    rows = []
    for name, (algo, fs, vn, hp) in models.items():
        t0 = time.time()
        cols = sets[fs]
        trm, wm = tr, w
        if hp.get("window_days"):  # 方案 B：只用最近 window_days 天训练
            trm = tr & (ts >= vs - pd.Timedelta(days=hp["window_days"])).values
            wm = time_weights(ts[trm], vs)
        ytr = y[trm] / sg[trm] if vn else y[trm]
        if vn:
            ytr = np.clip(ytr, -10, 10)
        X = d[cols].values
        kept = [] if keep is not None else None
        preds = fit_predict(algo, X[trm], ytr, wm, [X[m] for _, m in evals], hp, kept)
        if keep is not None:
            keep[name] = dict(models=kept, cols=cols, vn=vn)
        for (age, m), p in zip(evals, preds):
            pz = p if vn else p / sg[m]   # 统一存到 z 空间
            rows.append(pd.DataFrame({"model": name, "fold": k, "age": age, "Timestamp": ts[m].values,
                                      "pred_z": pz, "sigma": sg[m], "y": y[m]}))
        r0 = rows[-len(evals)]
        msg = f"{np.corrcoef(r0.pred_z * r0.sigma, r0.y)[0, 1]:+.4f}" if k < N_FOLDS else "test"
        print(f"  fold {k:2d} {vs.date()} {name:11s} age0 σ¹ pearson={msg} ({time.time()-t0:.0f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=f"0-{N_FOLDS}")
    ap.add_argument("--models", default=None, help="逗号分隔的模型子集")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--tag", default="", help="输出到 outputs/fresh_<tag>/")
    ap.add_argument("--drop", default="", help="删除的因子，逗号分隔（删因子实验）")
    args = ap.parse_args()
    a, b = map(int, args.folds.split("-"))
    want = DEFAULT_MODELS if args.models is None else args.models.split(",")
    models = {k: v for k, v in MODELS.items() if k in want}
    for k, (algo, fs, vn, hp) in list(models.items()):
        hp = dict(hp, seed_offset=args.seed_offset, **({"seeds": args.seeds} if args.seeds else {}))
        models[k] = (algo, fs, vn, hp)
    odir = f"{OUT}/fresh" + (f"_{args.tag}" if args.tag else "")
    d = load()
    meta = {"Timestamp", "Target", "is_test", "sigma"}
    cols = [c for c in d.columns if c not in meta]
    assert len(cols) == 156, len(cols)
    sets = feature_sets(cols)
    drop = [c for c in args.drop.split(",") if c]
    assert all(c in cols for c in drop), [c for c in drop if c not in cols]
    sets = {k: [c for c in v if c not in drop] for k, v in sets.items()}
    if drop:
        print(f"drop {len(drop)} features: {drop}", flush=True)
    os.makedirs(odir, exist_ok=True)
    for k in range(a, b + 1):
        path = f"{odir}/fold_{k:02d}.parquet"
        if os.path.exists(path):
            continue
        run_fold(d, k, sets, models).to_parquet(path)


if __name__ == "__main__":
    main()
