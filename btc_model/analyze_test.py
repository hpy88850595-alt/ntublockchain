"""测试期打分 + 分数归因（事后评估，不用于选择方案）。

Pearson 可精确分解为逐根 K 线贡献之和：
    r = Σ_t c_t,  c_t = (p_t − p̄)(y_t − ȳ) / (n σ_p σ_y)
因此任意子集（极端 K 线、周末、某一天）的贡献可直接相加，所有子集贡献之和 = 总分。
输出 results/test_analysis.md。
"""
import glob
import numpy as np, pandas as pd

# 改进路径（按时间顺序），用于逐步比较
LINEAGE = ["blend", "fresh_selected", "postproc_selected", "segment_A", "planB_selected"]
KEY = LINEAGE + ["postproc_robust", "planB_all_windows"]

te = pd.read_csv("test.csv", parse_dates=["Timestamp"])
te["y"] = np.log(te.Close.shift(-1) / te.Close)
H = len(te) // 2
te["half"] = np.where(np.arange(len(te)) < H, "public", "private")
te = te.dropna(subset=["y"]).reset_index(drop=True)
subs = {}
for f in sorted(glob.glob("submissions/submission_*.csv")):
    s = pd.read_csv(f)
    subs[f.split("submission_")[1][:-4]] = s.Prediction.values[: len(te)]

L = ["# 测试期打分与分数归因", "",
     "公榜 = 前半（10-16 → 10-31），私榜 = 后半（10-31 → 11-15）。本地评分已与 Kaggle 公榜核对一致。",
     "**仅用于事后评估**：所有方案都只用训练期验证选择。", ""]


def contrib(p, y):
    p, y = p - p.mean(), y - y.mean()
    return p * y / (len(p) * p.std() * y.std())


# ---------------------------------------------------------------- 1. 总排名
rows = []
for name, p in subs.items():
    r = {"file": name}
    for half in ["public", "private"]:
        m = (te.half == half).values
        c = contrib(p[m], te.y.values[m])
        ext = np.abs(te.y.values[m]) >= np.quantile(np.abs(te.y.values[m]), 0.99)
        wk = (te.Timestamp.dt.dayofweek.values[m] >= 5)
        r[half] = c.sum()
        r[f"{half}_ext"] = c[ext].sum()
        r[f"{half}_rest"] = c[~ext].sum()
        r[f"{half}_wkend"] = c[wk].sum()
    r["full"] = contrib(p, te.y.values).sum()
    rows.append(r)
R = pd.DataFrame(rows).sort_values("private", ascending=False).reset_index(drop=True)
R.to_csv("results/test_analysis.csv", index=False)
L += ["## 1. 全部提交排名（按私榜）", "",
      "极端 = 该半段 |收益| 最大的 1% K 线（约 14 根）；其余 = 剩下 99%。两者相加 = 总分。", "",
      "| # | 文件 | 公榜 | 私榜 | 全期 | 公榜:极端 | 公榜:其余 | 私榜:极端 | 私榜:其余 | 私榜:周末 |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for i, x in R.iterrows():
    L.append(f"| {i+1} | {x.file} | {x.public:+.4f} | {x.private:+.4f} | {x.full:+.4f} | {x.public_ext:+.4f} | "
             f"{x.public_rest:+.4f} | {x.private_ext:+.4f} | {x.private_rest:+.4f} | {x.private_wkend:+.4f} |")

# ---------------------------------------------------------------- 2. 改进路径逐步归因
L += ["", "## 2. 改进路径：每一步分数变化来自哪里", "",
      "| 步骤 | 半段 | 总变化 | 极端 K 线 | 其余 K 线 | 周末 | 工作日 |", "|---|---|---|---|---|---|---|"]
lin = [n for n in LINEAGE if n in subs]
for a, b in zip(lin[:-1], lin[1:]):
    for half in ["public", "private"]:
        m = (te.half == half).values
        y = te.y.values[m]
        ca, cb = contrib(subs[a][m], y), contrib(subs[b][m], y)
        d = cb - ca
        ext = np.abs(y) >= np.quantile(np.abs(y), 0.99)
        wk = te.Timestamp.dt.dayofweek.values[m] >= 5
        L.append(f"| {a} → {b} | {half} | {d.sum():+.4f} | {d[ext].sum():+.4f} | {d[~ext].sum():+.4f} | "
                 f"{d[wk].sum():+.4f} | {d[~wk].sum():+.4f} |")

# ---------------------------------------------------------------- 3. 按天归因（最新方案）
latest = lin[-1]
L += ["", f"## 3. 按天归因：{latest}（贡献绝对值最大的 8 天）", "",
      "| 日期 | 半段 | 星期 | 当日贡献 | 当日最大 |收益| | 当日收益标准差 |", "|---|---|---|---|---|---|"]
for half in ["public", "private"]:
    m = (te.half == half).values
    d = te[m].assign(c=contrib(subs[latest][m], te.y.values[m]))
    g = d.groupby(d.Timestamp.dt.date).agg(c=("c", "sum"), mx=("y", lambda v: v.abs().max()), sd=("y", "std"))
    for day, x in g.reindex(g.c.abs().sort_values(ascending=False).index).head(8).iterrows():
        L.append(f"| {day} | {half} | {pd.Timestamp(day).day_name()[:3]} | {x.c:+.4f} | {x.mx:.4f} | {x.sd:.4f} |")

# ---------------------------------------------------------------- 4. 预测相关性
k = [n for n in KEY if n in subs]
C = np.corrcoef(np.array([subs[n] for n in k]))
L += ["", "## 4. 关键提交之间的预测相关性", "", "| | " + " | ".join(k) + " |", "|---" * (len(k) + 1) + "|"]
for i, n in enumerate(k):
    L.append(f"| {n} | " + " | ".join(f"{C[i, j]:.3f}" for j in range(len(k))) + " |")

# ---------------------------------------------------------------- 5. 去掉单日的稳健性
L += ["", "## 5. 私榜对单日的依赖：去掉 11-15（测试期最后约 3 小时）后重新计算 Pearson", "",
      "| 文件 | 私榜 | 私榜去 11-15 | 公榜 | 全期去 11-15 |", "|---|---|---|---|---|"]
last = te.Timestamp.dt.date.astype(str).values == "2026-11-15"
for x in R.itertuples():
    p = subs[x.file]
    m = (te.half == "private").values & ~last
    r1 = np.corrcoef(p[m], te.y.values[m])[0, 1]
    r2 = np.corrcoef(p[~last], te.y.values[~last])[0, 1]
    L.append(f"| {x.file} | {x.private:+.4f} | {r1:+.4f} | {x.public:+.4f} | {r2:+.4f} |")

open("results/test_analysis.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
