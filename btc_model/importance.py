"""因子重要性：最终融合 A3 的三个模型（lgb_esvn / cat_full / cat_esvn），用全部训练数据重训（与测试期预测一致）。

LightGBM：分裂增益 (gain)；CatBoost：PredictionValuesChange。每个模型内部归一化到 100%，再三模型等权平均
（某模型未使用的因子记 0）。输出 results/feature_importance.csv 与 results/feature_importance.png。
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.fresh_cv import load, feature_sets, time_weights, TEST_START, EMBARGO

d = load()
cols = [c for c in d.columns if c not in {"Timestamp", "Target", "is_test", "sigma"}]
sets = feature_sets(cols)
lab = (d.Target.notna() & ~d.is_test & (d.Timestamp < TEST_START - EMBARGO)).values
ts, y, sg = d.Timestamp[lab], d.Target.values[lab], d.sigma.values[lab]
w = time_weights(ts, TEST_START)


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


imp = {}
import lightgbm as lgb
from catboost import CatBoostRegressor
# lgb_esvn：波动率归一目标，3 个种子
fs = sets["base_esvn"]; yz = np.clip(y / sg, -10, 10); yz = yz / yz.std()
g = np.zeros(len(fs))
for seed in range(3):
    params = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                  feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                  seed=seed, num_threads=4)
    bst = lgb.train(params, lgb.Dataset(d.loc[lab, fs].values, yz, weight=w), num_boost_round=200)
    g += bst.feature_importance("gain")
imp["lgb_esvn"] = pd.Series(g / g.sum(), index=fs)
# cat_full（原始目标）与 cat_esvn（波动率归一目标），各 3 个种子
for name, fs_key, vn in [("cat_full", "full", False), ("cat_esvn", "all", True)]:
    fs = sets[fs_key]
    t = np.clip(y / sg, -10, 10) if vn else y
    t = t / t.std()
    g = np.zeros(len(fs))
    for seed in range(3):
        m = CatBoostRegressor(loss_function="Huber:delta=1.0", iterations=400, learning_rate=0.05, depth=6,
                              l2_leaf_reg=10, random_seed=seed, verbose=0, thread_count=4)
        m.fit(d.loc[lab, fs].values, t, sample_weight=w)
        g += m.get_feature_importance()
    imp[name] = pd.Series(g / g.sum(), index=fs)

T = pd.DataFrame(imp).reindex(cols).fillna(0.0)
T["综合"] = T[["lgb_esvn", "cat_full", "cat_esvn"]].mean(axis=1)
T["类别"] = [family(c) for c in T.index]
T = T.sort_values("综合", ascending=False)
T["排名"] = np.arange(1, len(T) + 1)
T["累计"] = T["综合"].cumsum()
T.index.name = "因子"
T.to_csv("results/feature_importance.csv", float_format="%.6f")

# ---------------------------------------------------------------- 柱状图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SURF, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
FAM = {"基础因子": "#257de0", "多周期 MTF": "#f47230", "HMM 状态": "#00b894",
       "指数平滑 ES": "#f2a600", "波动率归一 VN": "#ee7fac"}

n = len(T)
row = 0.16  # 英寸 / 行
fig, ax = plt.subplots(figsize=(9, 1.6 + n * row), dpi=150)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
vals = T["综合"].values * 100
ypos = np.arange(n)[::-1]
bh = 0.72
ax.barh(ypos, vals, height=bh, color=[FAM[f] for f in T["类别"]], linewidth=0)
for yv, v in zip(ypos, vals):
    ax.text(v + vals.max() * 0.008, yv, f"{v:.2f}%", va="center", ha="left", fontsize=6.2, color=INK2)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{i}. {c}" for i, c in zip(T["排名"], T.index)], fontsize=6.5, color=INK)
ax.set_ylim(-0.8, n - 0.2)
ax.set_xlim(0, vals.max() * 1.12)
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
ax.tick_params(axis="x", colors=INK2, labelsize=7, length=0)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("综合重要性（三模型归一化后平均，%）", color=INK2, fontsize=8)
ax.legend(handles=[Patch(facecolor=c, label=f"{k}（{(T['类别'] == k).sum()} 个，合计 {T.loc[T['类别'] == k, '综合'].sum():.1%}）")
                   for k, c in FAM.items()],
          loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
fig.suptitle(f"全部 {n} 个因子的重要性排名（最终融合 A3：lgb_esvn + cat_full + cat_esvn）",
             x=0.02, ha="left", fontsize=11, color=INK, y=0.999)
fig.text(0.02, 0.993 - 0.25 / (1.6 + n * row), "LightGBM 用分裂增益，CatBoost 用 PredictionValuesChange；每个模型内部归一化后等权平均，未使用的因子记 0。",
         fontsize=7.5, color=INK2, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig("results/feature_importance.png", facecolor=SURF)

# 汇总
print(T.groupby("类别")["综合"].agg(["count", "sum"]).sort_values("sum", ascending=False))
print(T[["排名", "类别", "综合", "lgb_esvn", "cat_full", "cat_esvn", "累计"]].head(20).to_string(float_format=lambda v: f"{v:.4f}"))
print("前 N 个因子占 50% / 80%：", int((T["累计"] < 0.5).sum()) + 1, int((T["累计"] < 0.8).sum()) + 1)
