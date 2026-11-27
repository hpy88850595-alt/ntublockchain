"""CV（8 折扩展窗口）+ 留出集 + 全量训练生成提交文件。

用法: python btc_model/run.py --model lgb --feats base       # LightGBM, 87 因子
      python btc_model/run.py --model lgb --feats full       # LightGBM, 118 因子 (MTF+HMM)
      python btc_model/run.py --model cat --feats base --iters 400
      python btc_model/run.py --model cat --feats full --iters 400
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.features import load_ohlcv, base_features, mtf_features, fit_hmm, hmm_filter

TRAIN_START = "2018-01-01"
HOLDOUT_START = pd.Timestamp("2026-08-17")   # 留出集：最后约 60 天
N_FOLDS, FOLD_DAYS = 8, 90                    # CV：留出集之前 8 个 90 天折
EMBARGO = pd.Timedelta("1h")                  # 训练集末尾与验证集之间的隔离
HALF_LIFE_DAYS = 365
HMM_FIT_END = "2024-01-01"                    # HMM 只用最早 CV 折之前的数据拟合
OUT = "outputs"


def load(cache=f"{OUT}/features.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = load_ohlcv("data/train.csv", "test.csv")
    df = df[df.Timestamp >= "2017-01-01"].reset_index(drop=True)  # 2017 仅作因子预热
    params = fit_hmm(df, fit_end=HMM_FIT_END)
    b, m, h = base_features(df), mtf_features(df), hmm_filter(df, params)
    out = pd.concat([df[["Timestamp", "Target"]], b, m, h], axis=1)
    out["is_test"] = df["Target"].isna().values & (df.Timestamp >= "2026-10-16 03:15").values
    out = out[out.Timestamp >= TRAIN_START].reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(cache)
    return out


def time_weights(ts, end):
    age = (end - ts).dt.total_seconds().values / 86400
    return np.power(0.5, age / HALF_LIFE_DAYS)


def fit_predict(model, Xtr, ytr, wtr, Xte, args):
    s = ytr.std()
    yz = ytr / s  # 标准化后 Huber 的 delta=1 对应 1 个标准差
    preds = []
    if model == "lgb":
        import lightgbm as lgb
        for seed in range(args.seeds):
            params = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=31,
                          min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7,
                          bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=seed, num_threads=4)
            bst = lgb.train(params, lgb.Dataset(Xtr, yz, weight=wtr), num_boost_round=args.iters)
            preds.append(bst.predict(Xte))
    else:
        from catboost import CatBoostRegressor
        for seed in range(args.seeds):
            m = CatBoostRegressor(loss_function="Huber:delta=1.0", iterations=args.iters, learning_rate=0.05,
                                  depth=6, l2_leaf_reg=10, random_seed=seed, verbose=0, thread_count=4)
            m.fit(Xtr, yz, sample_weight=wtr)
            preds.append(m.predict(Xte))
    return np.mean(preds, axis=0) * s


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lgb", "cat"], default="lgb")
    ap.add_argument("--feats", choices=["base", "full"], default="base")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    args.iters = args.iters or (200 if args.model == "lgb" else 400)
    args.seeds = args.seeds or (5 if args.model == "lgb" else 1)
    name = args.name or f"{args.model}_{args.feats}_{args.iters}"

    d = load()
    meta = {"Timestamp", "Target", "is_test"}
    cols = [c for c in d.columns if c not in meta]
    if args.feats == "base":
        cols = cols[:87]
    print(f"[{name}] {len(cols)} features, seeds={args.seeds}, iters={args.iters}", flush=True)
    lab = d[~d.is_test & d.Target.notna()].reset_index(drop=True)
    test = d[d.is_test].reset_index(drop=True)
    X, y, ts = lab[cols].values, lab.Target.values, lab.Timestamp

    res = {"name": name, "n_features": len(cols), "folds": []}
    oof = []
    for k in range(N_FOLDS):
        vs = HOLDOUT_START - pd.Timedelta(days=FOLD_DAYS * (N_FOLDS - k))
        ve = vs + pd.Timedelta(days=FOLD_DAYS)
        tr = (ts < vs - EMBARGO).values
        va = ((ts >= vs) & (ts < ve)).values
        t0 = time.time()
        p = fit_predict(args.model, X[tr], y[tr], time_weights(ts[tr], vs), X[va], args)
        pc = pearson(p, y[va])
        res["folds"].append({"start": str(vs.date()), "pearson": pc})
        oof.append(pd.DataFrame({"Timestamp": ts[va].values, "pred": p, "y": y[va]}))
        print(f"  fold {k} {vs.date()}..{ve.date()} pearson={pc:+.4f} ({time.time()-t0:.0f}s)", flush=True)
    f = np.array([x["pearson"] for x in res["folds"]])
    res.update(cv_mean=f.mean(), cv_std=f.std(), cv_pos=int((f > 0).sum()), cv_mean_minus_std=f.mean() - f.std())

    # 留出集
    tr = (ts < HOLDOUT_START - EMBARGO).values
    ho = (ts >= HOLDOUT_START).values
    p = fit_predict(args.model, X[tr], y[tr], time_weights(ts[tr], HOLDOUT_START), X[ho], args)
    yh = y[ho]
    res["holdout"] = pearson(p, yh)
    # 去掉最剧烈 1% 的 K 线（按 |target|）
    keep = np.abs(yh) < np.quantile(np.abs(yh), 0.99)
    res["holdout_ex_top1pct"] = pearson(p[keep], yh[keep])
    oof.append(pd.DataFrame({"Timestamp": ts[ho].values, "pred": p, "y": yh}))
    print(f"  CV {res['cv_mean']:+.4f} ± {res['cv_std']:.4f} ({res['cv_pos']}/8 正)  "
          f"holdout {res['holdout']:+.4f}  (去 top1% {res['holdout_ex_top1pct']:+.4f})", flush=True)

    # 全量训练 → 测试集
    end = test.Timestamp.min()
    p = fit_predict(args.model, X, y, time_weights(ts, end), test[cols].values, args)
    sub = pd.DataFrame({"Timestamp": test.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"), "Prediction": p})
    os.makedirs(f"{OUT}/submissions", exist_ok=True)
    sub.to_csv(f"{OUT}/submissions/submission_{name}.csv", index=False)
    pd.concat(oof).to_parquet(f"{OUT}/oof_{name}.parquet")
    with open(f"{OUT}/result_{name}.json", "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"  wrote submission_{name}.csv ({len(sub)} rows)", flush=True)


if __name__ == "__main__":
    main()
