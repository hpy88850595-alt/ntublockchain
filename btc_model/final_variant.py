"""用某个变体的折预测（+ CatBoost 额外种子）走最终流水线，生成提交并报告验证集指标。

用法: python btc_model/final_variant.py <基础目录> <额外种子目录> <输出名>
例:   python btc_model/final_variant.py fresh_D1 fresh_D1s12 drop_D1_3seed
流水线与 segment_A 相同：A3 z 归一等权 → park96 截顶 2× → p=3 → 周末权重（walk-forward）。
"""
import glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.postproc import sigma_table, fold_corr, fold_std_norm
from btc_model.segment_weight import MIN_HIST, SEL, CONF

A3 = ["lgb_esvn", "cat_full", "cat_esvn"]


def load(base, extra):
    R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"outputs/{base}/fold_*.parquet"))])
    R = R[(R.age == 0) & R.model.isin(A3)]
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"outputs/{extra}/fold_*.parquet"))])
    E = E[E.age == 0]
    assert R.fold.nunique() == 25 and E.fold.nunique() == 25
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z")
    X = E.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reindex(W.index)
    for m in X.columns:
        W[m] = (W[m] + 2 * X[m]) / 3  # 原 1 个种子 + 新 2 个种子
    W = W.reset_index().merge(R[R.model == "lgb_esvn"][["fold", "Timestamp", "y"]], on=["fold", "Timestamp"])
    return W.sort_values(["fold", "Timestamp"]).reset_index(drop=True), list(X.columns)


def pipeline(W):
    cfg = json.load(open("results/postproc_selected.json"))
    lam = json.load(open("results/segment_selected.json"))["lam"]
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    f, y = W.fold.values, W.y.fillna(0).values
    for m in A3:
        W[m] = fold_std_norm(W[m].values, f)
    z = fold_std_norm(W[A3].mean(axis=1).values, f)
    x = z * np.minimum(W[cfg["sigma"]].values, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values) ** cfg["p"]
    wk = (W.Timestamp.dt.dayofweek >= 5).values
    sc = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
    ov = fold_corr(z, y, f)[:24]
    for k in range(MIN_HIST, 25):
        r_ = f == k
        w = np.ones(r_.sum())
        for lv in (False, True):
            w[wk[r_] == lv] = np.clip(1 + lam * (np.nanmean(sc[lv][:k]) / np.mean(ov[:k]) - 1), 0.5, 2.0)
        x[r_] *= np.clip(w, 0.5, 2.0)
    return W, x, fold_corr(x, y, f)


def main():
    base, extra, name = sys.argv[1:4]
    W, used = load(base, extra)
    W, x, pr = pipeline(W)
    s, c = pr[list(SEL)], pr[list(CONF)]
    print(f"{name}（额外种子：{used}）")
    print(f"  验证：第 6–17 折 mean {s.mean():+.4f} std {s.std():.4f} mean−std {s.mean()-s.std():+.4f}；"
          f"第 18–23 折 mean {c.mean():+.4f}；全 24 折 {pr[:24].mean():+.4f}")
    ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
    t = W.fold.values == 24
    assert t.sum() == len(ref) and (W.Timestamp[t].values == ref.Timestamp.values).all()
    p = x[t]
    pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"),
                  "Prediction": p / p.std() * 5e-4}).to_csv(f"submissions/submission_{name}.csv", index=False)
    print(f"  已写入 submissions/submission_{name}.csv")


if __name__ == "__main__":
    main()
