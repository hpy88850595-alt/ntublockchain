"""汇总置换重要性：表格 + 柱状图（全部因子 / 分组）。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from btc_model.perm_importance import family

F = pd.read_parquet("outputs/perm_feature_raw.parquet")
Gr = pd.read_parquet("outputs/perm_group_raw.parquet")
base = F[F.feature == "__base__"].set_index("fold")
F = F[F.feature != "__base__"]
nf = F.fold.nunique()


def agg(df, key):
    g = df.groupby(key)
    out = pd.DataFrame({"mean": g.d_pipe.mean() * 100, "se": g.d_pipe.std() / np.sqrt(nf) * 100,
                        "pos": g.d_pipe.apply(lambda v: (v > 0).mean()), "z_mean": g.d_z.mean() * 100})
    out["t"] = out["mean"] / out["se"]
    return out.sort_values("mean", ascending=False)


T = agg(F, "feature")
T["类别"] = [family(c) for c in T.index]
T["排名"] = np.arange(1, len(T) + 1)
gain = pd.read_csv("results/feature_importance.csv", index_col=0)
T["增益排名"] = gain["排名"].reindex(T.index).values
T.index.name = "因子"
T.to_csv("results/perm_importance.csv", float_format="%.5f")
GT = agg(Gr, "group")
GT["n"] = Gr.groupby("group").n.first()
GT.to_csv("results/perm_groups.csv", float_format="%.5f")

rho = T[["排名", "增益排名"]].corr(method="spearman").iloc[0, 1]
L = ["# 置换重要性（24 个验证折，最终流水线 Pearson 的下降）", "",
     f"基准：最终流水线各折 Pearson 均值 {base.d_pipe.mean():+.4f}；z 空间（不乘 σ、不加周末权重）{base.d_z.mean():+.4f}。",
     "单位：Pearson 下降 ×100（例：0.30 = 打乱后 Pearson 降低 0.0030）。SE = 跨折标准误；正折 = 下降为正的折占比。",
     f"与增益重要性排名的 Spearman 相关：{rho:.2f}。", "",
     "## 因子组（同时打乱整组，保留组内相关）", "",
     "| 组 | 因子数 | 下降(流水线) | SE | t | 正折 | 下降(z 空间) |", "|---|---|---|---|---|---|---|"]
for g, x in GT.iterrows():
    L.append(f"| {g} | {int(x.n)} | {x['mean']:+.3f} | {x.se:.3f} | {x.t:+.1f} | {x.pos:.0%} | {x.z_mean:+.3f} |")
L += ["", "## 单因子前 30", "", "| # | 因子 | 类别 | 下降(流水线) | SE | t | 正折 | 下降(z 空间) | 增益排名 |",
      "|---|---|---|---|---|---|---|---|---|"]
for c, x in T.head(30).iterrows():
    L.append(f"| {x.排名} | {c} | {x.类别} | {x['mean']:+.3f} | {x.se:.3f} | {x.t:+.1f} | {x.pos:.0%} | {x.z_mean:+.3f} | {int(x.增益排名)} |")
neg = T[T.t < -2]
L += ["", f"## 显著为负的因子（t < −2，打乱后反而变好）：{len(neg)} 个", ""]
L += [f"- {c}（{x['mean']:+.3f}，t={x.t:+.1f}，增益排名 {int(x.增益排名)}）" for c, x in neg.iterrows()] or ["- 无"]
sig = (T.t > 2).sum()
L += ["", f"t > 2 的因子：{sig} 个；|t| ≤ 2（与 0 无显著差异）：{((T.t.abs() <= 2)).sum()} 个。"]
open("results/perm_importance.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ---------------------------------------------------------------- 图
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
SURF, INK, INK2, GRID, ZERO = "#ffffff", "#191919", "#666666", "#e6e6e6", "#999999"
FAM = {"基础因子": "#257de0", "多周期 MTF": "#f47230", "HMM 状态": "#00b894",
       "指数平滑 ES": "#f2a600", "波动率归一 VN": "#ee7fac"}


def barchart(df, labels, colors, title, sub, path, legend=True):
    n = len(df)
    fig, ax = plt.subplots(figsize=(9.5, 1.8 + n * 0.16 if n > 30 else 1.8 + n * 0.34), dpi=150)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    v, se = df["mean"].values, df["se"].values
    yp = np.arange(n)[::-1]
    ax.barh(yp, v, height=0.72, color=colors, linewidth=0)
    ax.errorbar(v, yp, xerr=se, fmt="none", ecolor=INK2, elinewidth=0.6, capsize=0, alpha=0.7)
    span = max(np.abs(v).max() + se.max(), 1e-6)
    for y_, val, s_ in zip(yp, v, se):
        x = val + np.sign(val if val else 1) * (s_ + span * 0.01)
        ax.text(x, y_, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=6.2, color=INK2)
    ax.axvline(0, color=ZERO, linewidth=0.8)
    ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=6.5 if n > 30 else 8, color=INK)
    ax.set_ylim(-0.8, n - 0.2)
    lo = min(0, (v - se).min()) - span * 0.12
    ax.set_xlim(lo, (v + se).max() + span * 0.14)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", colors=INK2, labelsize=7, length=0); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("打乱后 Pearson 下降 ×100（灰线 = ±1 SE；负值 = 打乱后反而更好）", color=INK2, fontsize=8)
    if legend:
        ax.legend(handles=[Patch(facecolor=c, label=k) for k, c in FAM.items()], loc="lower right", fontsize=8,
                  frameon=False, labelcolor=INK)
    H = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK, y=1 - 0.08 / H)
    fig.text(0.02, 1 - 0.36 / H, sub, fontsize=7.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / H))
    fig.savefig(path, facecolor=SURF)


sub = f"24 个 30 天验证折；每折重训 A3（训练截至该折开始），按最终提交流水线计分。基准 Pearson 均值 {base.d_pipe.mean():+.4f}。"
barchart(T, [f"{r}. {c}" for r, c in zip(T.排名, T.index)], [FAM[f] for f in T.类别],
         f"全部 {len(T)} 个因子的置换重要性（从大到小）", sub, "results/perm_importance.png")
gfam = lambda g: next((v for k, v in FAM.items() if g.startswith(k.split()[0])), "#257de0") if not g.startswith("ES + VN") else "#f2a600"
barchart(GT, [f"{g}（{int(n)}）" for g, n in zip(GT.index, GT.n)], [gfam(g) for g in GT.index],
         "因子组的置换重要性（整组同时打乱）", sub, "results/perm_groups.png", legend=False)
