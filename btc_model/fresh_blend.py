"""分析 fresh_cv 结果并选择融合方案、生成提交。

选择规则（事先固定，不看测试期价格）：
  - 选择集 = 第 0–17 折（年龄 0），按 mean−std 排序选出融合组合与 σ 幂次 p；
  - 确认集 = 第 18–23 折（最近 6 个月），只报告、不参与选择。
融合：各模型的 z 空间预测在每个窗口内除以自身标准差（不用标签），等权相加，再乘 sigma^p。
"""
import glob, itertools, json, os
import numpy as np, pandas as pd

OUT = "outputs"
SEL, CONF = range(0, 18), range(18, 24)
POWERS = [0.0, 0.5, 1.0, 1.5, 2.0]

R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{OUT}/fresh/fold_*.parquet"))], ignore_index=True)
R["window"] = R.fold + R.age
MODELS = list(R.model.unique())
lines = []
P = lambda s="": lines.append(s)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def gcorr(df, key, pred):
    """按 key 分组计算 Pearson(pred, y)，返回 float Series。"""
    return pd.Series({k: corr(pred(g), g.y) for k, g in df.groupby(key)}, dtype=float)


def stats(f):
    f = np.asarray(f)
    return dict(mean=f.mean(), std=f.std(), pos=int((f > 0).sum()), n=len(f), mms=f.mean() - f.std())


# ---------------------------------------------------------------- 1. 单模型 × σ 幂次（年龄 0）
fresh = R[(R.age == 0) & (R.fold < 24)]
P("## 1. 单模型，新鲜度对齐 (24 折 × 30 天，年龄 0)\n")
P("| 模型 | p | 全 24 折 mean | std | 正折 | mean−std | 选择集 0–17 | 确认集 18–23 |")
P("|---|---|---|---|---|---|---|---|")
for m in MODELS:
    g = fresh[fresh.model == m]
    for p in POWERS:
        f = gcorr(g, "fold", lambda x: x.pred_z * x.sigma ** p)
        a, s, c = stats(f), stats(f[f.index.isin(SEL)]), stats(f[f.index.isin(CONF)])
        P(f"| {m} | {p} | {a['mean']:+.4f} | {a['std']:.4f} | {a['pos']}/24 | {a['mms']:+.4f} | {s['mean']:+.4f} | {c['mean']:+.4f} |")

# ---------------------------------------------------------------- 2. 新鲜度效应
P("\n## 2. 模型年龄效应（同一批窗口 2–23，p=1）\n")
P("年龄 0 = 训练到窗口开始（与测试一致）；年龄 1/2 = 训练截止比窗口早 30/60 天（≈ 旧 90 天折的后 2/3）。\n")
P("| 模型 | 年龄 0 | 年龄 1 | 年龄 2 | 0→2 变化 |")
P("|---|---|---|---|---|")
same = R[(R.window >= 2) & (R.window <= 23)]
age_tab = {}
for m in MODELS:
    v = []
    for age in range(3):
        g = same[(same.model == m) & (same.age == age)]
        v.append(gcorr(g, "window", lambda x: x.pred_z * x.sigma).mean())
    age_tab[m] = v
    P(f"| {m} | {v[0]:+.4f} | {v[1]:+.4f} | {v[2]:+.4f} | {v[2]-v[0]:+.4f} |")

# ---------------------------------------------------------------- 3. 融合选择
wide = fresh.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
meta = fresh[fresh.model == MODELS[0]][["fold", "Timestamp", "sigma", "y"]]
wide = wide.merge(meta, on=["fold", "Timestamp"])
for m in MODELS:  # 每窗口按标准差归一
    wide[m] = wide[m] / wide.groupby("fold")[m].transform("std")


def blend_folds(combo, p, df=wide):
    z = df[list(combo)].mean(axis=1) * df.sigma ** p
    return gcorr(df.assign(b=z), "fold", lambda x: x.b)


rows = []
for r in range(1, len(MODELS) + 1):
    for combo in itertools.combinations(MODELS, r):
        for p in POWERS:
            f = blend_folds(combo, p)
            s, c, a = stats(f[f.index.isin(SEL)]), stats(f[f.index.isin(CONF)]), stats(f)
            # 集中度：最大 1% 的 |预测| 占预测平方和的比例（全部验证期）
            z = wide[list(combo)].mean(axis=1) * wide.sigma ** p
            q = (z ** 2).sort_values(ascending=False)
            conc = q.iloc[: len(q) // 100].sum() / q.sum()
            rows.append(dict(combo="+".join(combo), p=p, sel_mean=s["mean"], sel_std=s["std"], sel_mms=s["mms"],
                             sel_pos=s["pos"], conf_mean=c["mean"], conf_pos=c["pos"], all_mean=a["mean"],
                             all_mms=a["mms"], top1pct_share=conc))
tab = pd.DataFrame(rows).sort_values("sel_mms", ascending=False).reset_index(drop=True)
os.makedirs("results", exist_ok=True)
tab.to_csv("results/fresh_blend_candidates.csv", index=False)

P("\n## 3. 融合候选（按选择集 mean−std 排序，前 15）\n")
P("| # | 组合 | p | 选择集 mean | std | mean−std | 正折 | 确认集 mean | 正折 | 全 24 折 mean | top1% 占比 |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for i, r in tab.head(15).iterrows():
    P(f"| {i+1} | {r.combo} | {r.p} | {r.sel_mean:+.4f} | {r.sel_std:.4f} | {r.sel_mms:+.4f} | {r.sel_pos}/18 | "
      f"{r.conf_mean:+.4f} | {r.conf_pos}/6 | {r.all_mean:+.4f} | {r.top1pct_share:.1%} |")

# ---------------------------------------------------------------- 3b. σ 幂次稳健性（选中组合）
P(f"\n## 3b. σ 幂次稳健性：{tab.iloc[0].combo}\n")
P("去 top1%|y| = 每折去掉 |收益| 最大的 1% K 线后再算 Pearson，检验 p 的优势是否只来自极端行情。\n")
P("| p | 选择集 mean | 选择集中位数 | 确认集 mean | 确认集 去top1%|y| | 全 24 折 去top1%|y| |")
P("|---|---|---|---|---|---|")
_c = tab.iloc[0].combo.split("+")
for p in POWERS:
    b = wide.assign(b=wide[_c].mean(axis=1) * wide.sigma ** p)
    f = gcorr(b, "fold", lambda x: x.b)
    t = pd.Series({k: corr(g.b[g.y.abs() < g.y.abs().quantile(.99)], g.y[g.y.abs() < g.y.abs().quantile(.99)])
                   for k, g in b.groupby("fold")})
    P(f"| {p} | {f[f.index.isin(SEL)].mean():+.4f} | {f[f.index.isin(SEL)].median():+.4f} | {f[f.index.isin(CONF)].mean():+.4f} | "
      f"{t[t.index.isin(CONF)].mean():+.4f} | {t.mean():+.4f} |")

# ---------------------------------------------------------------- 4. 提交
test = R[R.fold == 24]
tw = test.pivot_table(index="Timestamp", columns="model", values="pred_z")
tw = tw / tw.std()
tsig = test[test.model == MODELS[0]].set_index("Timestamp").sigma.reindex(tw.index)
ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
assert len(tw) == len(ref) and (tw.index.values == ref.Timestamp.values).all()

best = tab.iloc[0]
best_p1 = tab[tab.p == 1.0].iloc[0]
all5 = tab[(tab.combo == "+".join(MODELS))].sort_values("sel_mms", ascending=False).iloc[0]
robust = tab[(tab.combo == best.combo) & (tab.p == 1.0)].iloc[0]   # 同组合、p=1：去极端K线后更稳
picks = {"fresh_selected": best, "fresh_robust_p1": robust, "fresh_best_p1": best_p1, "fresh_all5": all5}
os.makedirs("submissions", exist_ok=True)
P("\n## 4. 生成的提交文件\n")
P("| 文件 | 组合 | p | 选择集 mean−std | 确认集 mean | 测试期预测 top1% 占比 |")
P("|---|---|---|---|---|---|")
summary = {}
for name, r in picks.items():
    combo = r.combo.split("+")
    z = tw[combo].mean(axis=1) * tsig ** r.p
    pred = z / z.std() * 5e-4  # 量级还原到收益（不影响 Pearson）
    sub = pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"), "Prediction": pred.values})
    assert sub.Prediction.notna().all()
    sub.to_csv(f"submissions/submission_{name}.csv", index=False)
    q = (z ** 2).sort_values(ascending=False)
    share = q.iloc[: len(q) // 100].sum() / q.sum()
    P(f"| submission_{name}.csv | {r.combo} | {r.p} | {r.sel_mms:+.4f} | {r.conf_mean:+.4f} | {share:.1%} |")
    summary[name] = dict(combo=combo, p=float(r.p), sel_mms=float(r.sel_mms), conf_mean=float(r.conf_mean),
                         all_mean=float(r.all_mean), test_top1pct_share=float(share))
# 与旧融合提交的相关性
old = pd.read_csv("submissions/submission_blend.csv")
for name in picks:
    new = pd.read_csv(f"submissions/submission_{name}.csv")
    summary[name]["corr_with_old_blend"] = corr(new.Prediction, old.Prediction)
P("\n与旧 submission_blend.csv 的相关性：" + ", ".join(f"{k} {v['corr_with_old_blend']:.3f}" for k, v in summary.items()))
json.dump(dict(picks=summary, age_effect=age_tab), open("results/result_fresh.json", "w"), indent=2, ensure_ascii=False)
open("results/fresh_cv.md", "w").write("# 新鲜度对齐验证（24 × 30 天）\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
