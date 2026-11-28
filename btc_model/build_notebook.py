import nbformat as nbf

md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())
C = []

C.append(md(r"""
# segment_A 完整流程

本 notebook 把最终提交 `submissions/submission_segment_A.csv` 的生成过程按步骤串起来，并在最后核对结果与仓库中的文件完全一致。

**流程总览**

```
原始 15 分钟 K 线 (train.csv + test.csv)
  → 156 个因子（基础 87 + 多周期 27 + HMM 4 + 指数平滑 24 + 波动率归一 14）
  → 24 个 30 天验证折 + 测试折；每折训练截至该折开始（与测试期"新鲜度"一致）
  → 三个模型 A3：lgb_esvn（LightGBM）、cat_full（CatBoost）、cat_esvn（CatBoost），各 3 个种子
  → 后处理：各模型预测折内标准化 → 等权平均 → × min(Parkinson σ, 2×30天中位数)^3
  → 周末权重：walk-forward 估计（只用更早折的样本外表现），周末 ×≈1.77、工作日 ×≈0.89
  → 测试期预测 → 提交文件
```

**选择原则**：所有设计（模型组合、σ 幂次、截顶、周末权重）都只在训练期验证折上选择——第 0–17（或 6–17）折选择、第 18–23 折确认。测试期分数只在最后做事后评估，从不参与选择。

**运行方式**：在仓库根目录或 `notebooks/` 下运行。默认 `RUN_TRAINING = False`，直接读取已缓存的折预测（`outputs/fresh` + `outputs/fresh_s12`），几分钟内跑完；设为 `True` 会从头重训全部 25 折（约 1 小时，4 核）。

模型与因子的详细说明见 `docs/segment_A_模型与因子说明.md`。
"""))

C.append(code(r"""
import os, sys, glob, json, subprocess, warnings
warnings.filterwarnings("ignore")
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 160)

RUN_TRAINING = False        # True：从头重训全部折（约 1 小时）
RUN_LEAKAGE_CHECK = False   # True：运行截断泄漏检查（约 3 分钟）
print("工作目录:", os.getcwd())
"""))

C.append(md(r"""
## 1. 数据

- `train.csv.zip`：2012-01-01 起的 15 分钟 BTC K 线，含 `Target`；最后一根 2026-10-16 03:00。
- `test.csv`：2026-10-16 03:15 → 2026-11-15 03:15，共 2881 根，无 `Target`。
- 目标定义：`Target(T) = log(Close[T+1] / Close[T])`，即下一根 K 线的对数收益。
- 评分：每个时间段内预测与 Target 的 Pearson 相关系数（公榜 = 测试期前半，私榜 = 后半）。
"""))

C.append(code(r"""
from btc_model.features import load_ohlcv
if not os.path.exists("data/train.csv"):
    subprocess.run(["unzip", "-oq", "train.csv.zip", "train.csv", "-d", "data"], check=True)
raw = load_ohlcv("data/train.csv", "test.csv")
print(f"总行数 {len(raw):,}；训练 {raw.Target.notna().sum():,} 行，测试 {raw.Target.isna().sum():,} 行")
print("训练期:", raw.Timestamp[raw.Target.notna()].min(), "→", raw.Timestamp[raw.Target.notna()].max())
print("测试期:", raw.Timestamp[raw.Target.isna()].min(), "→", raw.Timestamp.max())
# 核对 Target 定义
t = raw[raw.Target.notna()].tail(100000)
print("Target 与 log(C[t+1]/C[t]) 最大差异:", float((np.log(t.Close.shift(-1) / t.Close) - t.Target).abs().max()))
raw.tail(3)
"""))

C.append(md(r"""
## 2. 因子

全部因子都是**因果**的：时间戳 T 那一行只使用 T 及之前的 K 线（含 T 的收盘价）。

| 类别 | 数量 | 代码 | 说明 |
|---|---|---|---|
| 基础因子 | 87 | `features.base_features` | 收益、波动率、K 线形态、成交量、均线、RSI、时间等 |
| 多周期 MTF | 27 | `features.mtf_features` | 1h / 4h / 1d 已完成 K 线的 8 个因子 + 当前未完成大周期的部分收益 |
| HMM 状态 | 4 | `features.fit_hmm` / `hmm_filter` | 3 状态高斯 HMM，仅用 2024-01-01 之前数据拟合，前向滤波得到状态概率 |
| 指数平滑 ES | 24 | `es_vn.es_vn_features` | 8 个噪声较大的单根因子做 EWM 平滑（半衰期 4/16/96 根） |
| 波动率归一 VN | 14 | `es_vn.es_vn_features` | 多周期收益、均线偏离、EMA 交叉除以 σ·√w |

另有 `sigma`：15 分钟收益平方的 EWM（半衰期 96 根 = 1 天）开方，用于目标归一化。

因子矩阵缓存在 `outputs/features_esvn.parquet`（不存在时自动计算，约 2 分钟）。
"""))

C.append(code(r"""
from btc_model.fresh_cv import load, feature_sets
d = load()
cols = [c for c in d.columns if c not in {"Timestamp", "Target", "is_test", "sigma"}]
sets = feature_sets(cols)
def family(c):
    if c.startswith("hmm_"): return "HMM 状态"
    if c.startswith(("1h_", "4h_", "1d_")): return "多周期 MTF"
    if c.startswith("es_"): return "指数平滑 ES"
    if c.startswith("vn_"): return "波动率归一 VN"
    return "基础因子"
print(f"因子矩阵 {d.shape}，共 {len(cols)} 个因子")
print(pd.Series([family(c) for c in cols]).value_counts().to_string())
print("\n各模型使用的因子集：", {k: len(v) for k, v in sets.items()})
"""))

C.append(code(r"""
# 可选：截断泄漏检查——在全量数据与截断数据上分别计算因子，截断点前的行必须完全一致
if RUN_LEAKAGE_CHECK:
    print(subprocess.run([sys.executable, "btc_model/check_leakage.py"], capture_output=True, text=True).stdout[-600:])
else:
    print("跳过（RUN_LEAKAGE_CHECK = False）。仓库中的最近一次结果：157 列，PASS。")
"""))

C.append(md(r"""
## 3. 验证设计：新鲜度对齐的 24 × 30 天滚动验证

测试期 30 天、模型训练到测试开始。为让验证与此一致：

- 把测试开始前的 720 天切成 24 个 30 天折；**第 k 折的模型只用该折开始前（再留 1 小时隔离）的数据训练**；
- 第 24 折 = 测试期，用全部训练数据训练；
- 样本权重按时间衰减（半衰期 365 天），越近的数据权重越大；
- 选择集：第 0–17 折（周末权重需要历史，用第 6–17 折）；确认集：第 18–23 折（最近 6 个月）。
"""))

C.append(code(r"""
from btc_model.fresh_cv import fold_start, N_FOLDS, FOLD_DAYS, TEST_START
folds = pd.DataFrame({"折": range(N_FOLDS + 1),
                      "开始": [fold_start(k) for k in range(N_FOLDS + 1)]})
folds["结束"] = folds["开始"] + pd.Timedelta(days=FOLD_DAYS)
folds.loc[N_FOLDS, "结束"] = raw.Timestamp.max()
folds["用途"] = ["预热（周末权重无历史）"] * 6 + ["选择集"] * 12 + ["确认集"] * 6 + ["测试期"]
folds.iloc[[0, 5, 6, 17, 18, 23, 24]]
"""))

C.append(md(r"""
## 4. 模型 A3

| 模型 | 算法 | 因子集 | 目标 | 主要参数 | 种子 |
|---|---|---|---|---|---|
| `lgb_esvn` | LightGBM | 基础 87 + ES/VN 38 = 125 | 波动率归一 `Target/σ`（截到 ±10） | Huber, lr 0.03, 31 叶, 200 轮, min_data_in_leaf 500, feature/bagging 0.7, L2 10 | 3 |
| `cat_full` | CatBoost | 基础 87 + MTF 27 + HMM 4 = 118 | 原始 `Target` | Huber, lr 0.05, 深度 6, 400 轮, L2 10 | 3 |
| `cat_esvn` | CatBoost | 全部 156 | 波动率归一 `Target/σ` | 同上 | 3 |

训练目标先除以自身标准差，使 Huber 的 delta=1 对应 1 个标准差。所有预测统一换算到 **z 空间**（预测 ÷ σ）：波动率归一模型的输出本身就是 z，原始目标模型的输出再除以 σ。

缓存结构：`outputs/fresh/fold_XX.parquet`（CatBoost 种子 0）+ `outputs/fresh_s12/`（CatBoost 种子 1、2），三个种子等权平均——与直接训练 3 个种子完全等价。
"""))

C.append(code(r"""
from btc_model.fresh_cv import MODELS, run_fold
A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
# 最终版本 CatBoost 用 3 个种子（缓存中为种子 0 + 额外种子 1、2）
pd.DataFrame([(m, *MODELS[m][:3], dict(MODELS[m][3], seeds=3)) for m in A3], columns=["模型", "算法", "因子集", "波动率归一目标", "参数"])
"""))

C.append(code(r"""
from btc_model.postproc import load_preds

cache_ok = (len(glob.glob("outputs/fresh/fold_*.parquet")) == 25 and len(glob.glob("outputs/fresh_s12/fold_*.parquet")) == 25)
if RUN_TRAINING or not cache_ok:
    # 从头训练：A3 三个模型，CatBoost 直接用 3 个种子（seed 0,1,2）
    spec = {m: (MODELS[m][0], MODELS[m][1], MODELS[m][2], dict(MODELS[m][3], seeds=3)) for m in A3}
    os.makedirs("outputs/nb_folds", exist_ok=True)
    for k in range(N_FOLDS + 1):
        p = f"outputs/nb_folds/fold_{k:02d}.parquet"
        if not os.path.exists(p):
            run_fold(d, k, sets, spec).to_parquet(p)
    R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("outputs/nb_folds/fold_*.parquet"))])
    R = R[R.age == 0]
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    W = W.merge(R[R.model == "lgb_esvn"][["fold", "Timestamp", "y"]], on=["fold", "Timestamp"])
    W = W.sort_values(["fold", "Timestamp"]).reset_index(drop=True)
    print("已从头训练并读取 outputs/nb_folds/")
else:
    W, extra = load_preds()   # outputs/fresh + outputs/fresh_s12（CatBoost 1+2 种子平均）
    print("读取缓存的折预测；CatBoost 已合并额外种子:", extra)
W = W[["fold", "Timestamp", "y"] + A3]
print(W.groupby("fold").size().describe()[["count", "min", "max"]].to_string())
W.head()
"""))

C.append(md(r"""
## 5. 后处理：标准化、等权融合、σ 缩放

1. 每个模型的 z 预测在每个折（窗口）内除以自身标准差——只用预测，不用标签，测试期同样可以计算；
2. 三个模型等权平均，再除以标准差；
3. 乘以 `σ_eff^p`：σ 用 Parkinson 波动率（高低价区间，EWM 半衰期 96 根），截顶到过去 30 天中位数的 2 倍，p = 3。

Pearson 会奖励"把预测幅度放在信号更可靠的时段"。验证显示高波动时段的可预测性更高，所以乘 σ^p；截顶 2× 防止极少数极端时段占据全部权重。参数在 2700 个后处理组合中按第 0–17 折 mean−std 选出（`btc_model/postproc.py`）。
"""))

C.append(code(r"""
from btc_model.postproc import sigma_table, fold_corr, fold_std_norm
cfg = json.load(open("results/postproc_selected.json"))
print("后处理配置:", {k: cfg[k] for k in ["combo", "h", "clip", "sigma", "cap", "p"]})

W = W.merge(sigma_table(), on="Timestamp", how="left")
f = W.fold.values
y = W.y.fillna(0).values          # 测试折没有标签，只用于验证折的计算
for m in A3:
    W[m] = fold_std_norm(W[m].values, f)
z = fold_std_norm(W[A3].mean(axis=1).values, f)
sg_raw = W[cfg["sigma"]].values
sg_eff = np.minimum(sg_raw, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values)
x = z * sg_eff ** cfg["p"]
print(f"σ 被截顶的比例：{(sg_raw > sg_eff).mean():.1%}")
"""))

C.append(md(r"""
## 6. 周末权重（walk-forward）

验证期内，周末的可预测性稳定高于工作日。权重的估计只用更早的折：

- 对第 k 折，计算第 0..k−1 折里"周末 z 预测的 Pearson 均值 ÷ 整体 Pearson 均值" = r；
- 权重 `w = clip(1 + λ·(r − 1), 0.5, 2)`，λ = 1；工作日同理；
- 前 6 折没有足够历史，w = 1；测试期（第 24 折）用全部 24 折估计。

在 4 个分组维度（时段、周末、1 天趋势、成交量）× 4 个 λ 中，按第 6–17 折 mean−std 选中"周末、λ=1"（`btc_model/segment_weight.py`）。
"""))

C.append(code(r"""
from btc_model.segment_weight import MIN_HIST
lam = json.load(open("results/segment_selected.json"))["lam"]
wk = (W.Timestamp.dt.dayofweek >= 5).values
seg = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
overall = fold_corr(z, y, f)[:24]

wtab = []
final = x.copy()
for k in range(25):
    rows = f == k
    w = np.ones(rows.sum())
    ww = {False: 1.0, True: 1.0}
    if k >= MIN_HIST:
        for lv in (False, True):
            r = np.nanmean(seg[lv][:k]) / np.mean(overall[:k])
            ww[lv] = float(np.clip(1 + lam * (r - 1), 0.5, 2.0))
            w[wk[rows] == lv] = ww[lv]
    final[rows] = x[rows] * np.clip(w, 0.5, 2.0)
    wtab.append((k, ww[True], ww[False]))
wtab = pd.DataFrame(wtab, columns=["折", "周末权重", "工作日权重"]).set_index("折")
wtab.T.round(2)
"""))

C.append(md(r"""
## 7. 验证结果

逐折 Pearson：z 空间（未缩放）、乘 σ^p 后、再加周末权重（最终）。
"""))

C.append(code(r"""
from btc_model.segment_weight import SEL, CONF
res = pd.DataFrame({"z 空间": fold_corr(z, y, f)[:24],
                    "× σ^p": fold_corr(x, y, f)[:24],
                    "最终（+周末权重）": fold_corr(final, y, f)[:24]})
res.index.name = "折"
sd = lambda v: float(np.std(v))   # 与其他报告一致：总体标准差 (ddof=0)
summ = pd.DataFrame({name: {"第 6–17 折 mean": s[list(SEL)].mean(), "std": sd(s[list(SEL)]),
                            "mean−std": s[list(SEL)].mean() - sd(s[list(SEL)]),
                            "第 18–23 折 mean": s[list(CONF)].mean(), "全 24 折 mean": s.mean(),
                            "正折数": int((s > 0).sum())} for name, s in res.items()})
summ.round(4)
"""))

C.append(code(r"""
# 逐折最终 Pearson（颜色 = 折的用途）
colors = {"预热": "#9c9c9c", "选择集": "#257de0", "确认集": "#f47230"}
use = ["预热"] * 6 + ["选择集"] * 12 + ["确认集"] * 6
fig, ax = plt.subplots(figsize=(10, 3.6), dpi=120)
ax.bar(res.index, res["最终（+周末权重）"], width=0.7, color=[colors[u] for u in use], linewidth=0)
ax.axhline(0, color="#999999", linewidth=0.8)
for s in ax.spines.values(): s.set_visible(False)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
ax.tick_params(length=0, colors="#666666")
ax.set_xticks(res.index)
ax.set_xticklabels([str(fold_start(k).date())[2:7] for k in res.index], rotation=45, fontsize=8)
ax.set_ylabel("Pearson", color="#666666")
ax.set_title("segment_A 各验证折 Pearson（最终流水线）", loc="left", fontsize=11, color="#191919")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], frameon=False, loc="upper right")
plt.tight_layout(); plt.show()
"""))

C.append(md(r"""
## 8. 生成提交文件并核对

测试折（第 24 折）的最终预测按标准差缩放到收益量级（`× 5e-4 / std`，不影响 Pearson），写入 `submissions/submission_segment_A_notebook.csv`，并与仓库中的 `submission_segment_A.csv` 逐行比较。
"""))

C.append(code(r"""
ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
t = f == 24
assert t.sum() == len(ref) and (W.Timestamp[t].values == ref.Timestamp.values).all()
p = final[t]
sub = pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"), "Prediction": p / p.std() * 5e-4})
sub.to_csv("submissions/submission_segment_A_notebook.csv", index=False)

old = pd.read_csv("submissions/submission_segment_A.csv")
print("行数:", len(sub), "| 列:", list(sub.columns), "| 缺失值:", int(sub.Prediction.isna().sum()))
print("时间戳与 sample_submission 一致:", bool((sub.Timestamp == old.Timestamp).all()))
print("与 submission_segment_A.csv 的最大差异:", float((sub.Prediction - old.Prediction).abs().max()))
print("相关系数:", float(np.corrcoef(sub.Prediction, old.Prediction)[0, 1]))
"""))

C.append(md(r"""
## 9. 事后评估（不参与任何选择）

用 `test.csv` 的收盘价计算真实目标，分别对前半（公榜）和后半（私榜）计算 Pearson。本地评分已与 Kaggle 公榜核对一致。

> 注意：私榜分数中约 +0.068 来自测试期最后约 3 小时（11-15 周日 00:00–03:15）的极端波动；去掉这一天后私榜约 +0.028。详见 `results/test_analysis.md`。
"""))

C.append(code(r"""
te = pd.read_csv("test.csv", parse_dates=["Timestamp"])
te["y"] = np.log(te.Close.shift(-1) / te.Close)
h = len(te) // 2
pr = sub.Prediction.values
pub = np.corrcoef(pr[:h], te.y.values[:h])[0, 1]
m = te.y.notna().values.copy(); m[:h] = False
priv = np.corrcoef(pr[m], te.y.values[m])[0, 1]
last = (te.Timestamp.dt.date.astype(str) == "2026-11-15").values
m2 = m & ~last
print(f"公榜（前半）{pub:+.4f}   私榜（后半）{priv:+.4f}   私榜去 11-15 {np.corrcoef(pr[m2], te.y.values[m2])[0, 1]:+.4f}")
"""))

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
import os
os.makedirs("notebooks", exist_ok=True)
nbf.write(nb, "notebooks/segment_A_workflow.ipynb")
print("written", len(C), "cells")
