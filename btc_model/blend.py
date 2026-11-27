"""融合：各模型预测先按标准差归一化再加权平均。
选择规则（预先固定）：CV 8 折 mean−std 最高者；并列看 holdout。只用 OOF/holdout，不看测试期价格。"""
import itertools, json, os
import numpy as np, pandas as pd

HOLDOUT_START = pd.Timestamp("2026-08-17")
N_FOLDS, FOLD_DAYS = 8, 90
MODELS = ["lgb_base_200", "lgb_full_200", "cat_base_400", "cat_full_400"]

oof = {m: pd.read_parquet(f"outputs/oof_{m}.parquet").set_index("Timestamp") for m in MODELS}
base = oof[MODELS[0]]
y = base.y.values
ts = base.index
P = pd.DataFrame({m: oof[m].pred.reindex(ts).values for m in MODELS}, index=ts)
fold_id = np.full(len(ts), -1)
for k in range(N_FOLDS):
    vs = HOLDOUT_START - pd.Timedelta(days=FOLD_DAYS * (N_FOLDS - k))
    fold_id[(ts >= vs) & (ts < vs + pd.Timedelta(days=FOLD_DAYS))] = k
ho = ts >= HOLDOUT_START


def score(w):
    p = np.zeros(len(ts))
    for m, wi in w.items():
        if wi == 0:
            continue
        # 每折内按该模型预测的标准差归一化（只是尺度，不用标签）
        x = P[m].values.copy()
        for k in list(range(N_FOLDS)) + [-2]:
            idx = ho if k == -2 else fold_id == k
            x[idx] = x[idx] / x[idx].std()
        p += wi * x
    f = np.array([np.corrcoef(p[fold_id == k], y[fold_id == k])[0, 1] for k in range(N_FOLDS)])
    return dict(cv_mean=f.mean(), cv_std=f.std(), cv_pos=int((f > 0).sum()), mms=f.mean() - f.std(),
                holdout=np.corrcoef(p[ho], y[ho])[0, 1])

cands = {}
for m in MODELS:
    cands[f"single:{m}"] = {m: 1.0}
for r in [2, 3, 4]:
    for combo in itertools.combinations(MODELS, r):
        cands["eq:" + "+".join(combo)] = {m: 1.0 for m in combo}
# 两大族等权：LGB 均值 与 CAT 均值 按 w:(1-w)
for w in [0.25, 0.5, 0.75]:
    cands[f"lgb{w:.2f}/cat{1-w:.2f}"] = {"lgb_base_200": w / 2, "lgb_full_200": w / 2,
                                         "cat_base_400": (1 - w) / 2, "cat_full_400": (1 - w) / 2}
rows = []
for name, w in cands.items():
    rows.append(dict(name=name, **score(w)))
tab = pd.DataFrame(rows).sort_values(["mms", "holdout"], ascending=False)
pd.set_option("display.width", 200)
print(tab.head(12).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
best = tab.iloc[0]
print("\nSELECTED:", best["name"])
w = cands[best["name"]]

# 生成提交：每个模型的测试预测按自身标准差归一化后加权
subs = {m: pd.read_csv(f"submissions/submission_{m}.csv") for m in MODELS}
pred = sum(wi * subs[m].Prediction / subs[m].Prediction.std() for m, wi in w.items() if wi)
scale = np.mean([subs[m].Prediction.std() for m in w if w[m]])  # 还原到收益量级（不影响 Pearson）
out = subs[MODELS[0]][["Timestamp"]].copy()
out["Prediction"] = pred / sum(w.values()) * scale
out.to_csv("submissions/submission_blend.csv", index=False)
tab.to_csv("results/blend_candidates.csv", index=False)
json.dump({"selected": best["name"], "weights": w, **{k: float(best[k]) for k in ["cv_mean", "cv_std", "mms", "holdout"]},
           "cv_pos": int(best["cv_pos"])}, open("results/result_blend.json", "w"), indent=2)
print("wrote submissions/submission_blend.csv", len(out))
