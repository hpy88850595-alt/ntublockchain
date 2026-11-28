"""生成并执行 notebooks/gemini_idea_results.ipynb（只读缓存结果）：python gemini_idea/build_notebook.py"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "gemini_idea_results.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# gemini-idea：15 分钟 BTC 对数收益预测 —— 结果与问题

**任务**：预测 $Target_t = \ln(Close_{t+1}/Close_t)$，指标为 Pearson ρ；test 共 2,881 根（前 15 天公榜，后 15 天私榜）。Starter Baseline：ρ = −0.03145。

```
OHLCV（train+test 按时间拼接）──► 68 个因果 z-score 因子 + 4 个日历编码
  ──► 5 折 purged/embargoed CV（LightGBM · CatBoost · Ridge · CNN-GRU[负 Pearson 损失]）
  ──► ref 段标准化 ──► SLSQP 非负权重 ──► × σ_eff^p ──► ±3σ 截断 ──► submission.csv
```

本 notebook **只读取缓存结果**（`outputs/gemini/`），不重新训练。完整复现：
`python -m gemini_idea.run_features && python -m gemini_idea.train && python -m gemini_idea.ensemble`（4 核约 25 分钟）。
""")

code(r"""
import os, sys
sys.path.insert(0, os.path.abspath("."))
from gemini_idea.config import SEED, OUT_DIR, REPORT_DIR, set_global_seed   # 种子统一在此固定
set_global_seed(SEED)

import numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from IPython.display import Markdown, display, Image
from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, results_to_markdown, pearson
from gemini_idea.train import load_frames
from gemini_idea.models import SIGMA_COL

pd.set_option("display.width", 200)
full, train_df, test_df, cols = load_frames()
print(f"SEED = {SEED}")
print(f"训练期 {train_df.Timestamp.iloc[0]} → {train_df.Timestamp.iloc[-1]}，{len(train_df):,} 行（2017 年起）")
print(f"测试期 {test_df.Timestamp.iloc[0]} → {test_df.Timestamp.iloc[-1]}，{len(test_df):,} 行；特征 {len(cols)} 个")
""")

md(r"""
## Module 1：Purged & Embargoed 时序交叉验证

- 训练期最后 450 天切成 **5 个 90 天验证块**，扩展窗口训练，只用验证块之前的数据。
- **Purge**：删除标签 $[i+1]$ 触及验证期的训练样本；**Embargo**：再空出 96 根（24 小时）。
- 每折的超参（轮数 / α / epoch）只在**训练折内部最后 90 天**（再隔 96 根）上选择，验证块从不参与选择。
""")

code(r"""
splitter = PurgedEmbargoTimeSeriesSplit()
folds = list(splitter.split(len(train_df)))
desc = splitter.describe(train_df["Timestamp"])
for tr, va in folds:                                     # 每折断言：训练在前，间隔 ≥ 96 根
    assert tr.max() < va.min() and va.min() - tr.max() - 1 >= 96
display(desc)
""")

md(r"""
## Module 2：平稳化 Alpha 因子与防泄露自检

所有因子先算无量纲原始值，再做**因果滚动 z-score**：$z_t = (x_t - \bar x_{[t-W,\,t-1]}) / s_{[t-W,\,t-1]}$，W = 30 天，统计量 `shift(1)` 不含当前行，固定常数 ±5 截断。不含原始 Open/High/Low/Close。
""")

code(r"""
fam = {"A 动量与反转": ("mom_", "acc_", "ret_lag", "rsi_dev", "ema_dev", "vnmom"),
       "B 波动率聚集": ("gk_", "park_", "rv_", "hl_ratio", "volratio"),
       "C K 线微观结构": ("body", "upper", "lower", "clpos", "shadow_imb"),
       "D 量价与流动性": ("dlogv", "vsurp", "corr_", "amihud", "vdir"),
       "E 日历（不做 z-score）": ("cal_",)}
def family(c):
    name = c[2:] if c.startswith("z_") else c
    return next(k for k, p in fam.items() if name.startswith(p))
fam_df = pd.Series([family(c) for c in cols], index=cols)
display(fam_df.groupby(fam_df).apply(lambda s: pd.Series({"数量": len(s), "示例": ", ".join(s.index[:5])})).unstack())
""")

md(r"""
### 防泄露自检

1. **静态源码扫描**：去掉注释和字符串后，`features.py` / `data.py` 中不得出现 `shift(-`、`diff(-`、`center=True`、`bfill`、全局缩放器、`.fit(`、`fillna(`。
2. **未来篡改测试**：把某一行之后的 OHLCV 改成 NaN / 随机噪声 / 直接截断，重新计算特征，该行及之前的特征必须**逐位相等**；同时篡改后的未来特征必须确实变化（测试本身有效）。

下面现场重跑（完整版在 `run_features.py` 中覆盖 5 个时点 × 3 种篡改）。
""")

code(r"""
from gemini_idea import leakage
from gemini_idea.data import load_raw, concat_train_test
print("静态扫描问题:", leakage.static_scan() or "无")
leakage.column_checks(cols)
raw_df, test_start = concat_train_test(*load_raw())
t0 = int(np.searchsorted(raw_df["Timestamp"].values, np.datetime64(test_start)))
tamper = leakage.future_tamper_test(raw_df, [t0, t0 + 1440], verbose=False)
display(tamper)
""")

code(r"""
ic = pd.read_csv(REPORT_DIR / "feature_ic.csv")
print("单因子 IC（各验证块上与 Target 的 Pearson），按 |均值| 前 10：")
display(ic.head(10).round(4))
""")

md(r"""
## Module 3：异构模型

| 模型 | 设置 |
|---|---|
| LightGBM | Huber(δ=1)，lr 0.02，max_depth 4，15 叶，min_child_samples 2000，colsample 0.6，subsample 0.7，λ=10 |
| CatBoost | Huber(δ=1)，lr 0.03，depth 4，Depthwise，min_data_in_leaf 2000，rsm 0.6，l2 10 |
| Ridge | 折内 1%/99% Winsorize + 折内 StandardScaler，α ∈ {10…10⁵} |
| CNN-GRU | 过去 16 根特征序列 → 因果 Conv1d → GRU(32) + 线性捷径，**损失 = −Pearson(pred, y)** |

训练目标统一为波动率归一化收益 $Target/\sigma$（σ = 收益平方 EWM、半衰期 1 天，因果），预测 × σ 回到收益空间。
""")

code(r"""
y = train_df["Target"].to_numpy()
sig = train_df[SIGMA_COL].to_numpy(dtype="float64")
names = ["lgb", "cat", "ridge", "nn"]
preds = {n: joblib.load(OUT_DIR / f"preds_{n}.pkl") for n in names}
res = [evaluate_oof(y, preds[n]["oof"] * sig, folds, n) for n in names]
display(Markdown(results_to_markdown(res)))

sel = pd.DataFrame({n: {k: v["choice"] for k, v in preds[n]["selection"].items()} for n in names})
sel.index.name = "fold"
print("inner holdout 选出的超参（lgb/cat=轮数，ridge=α，nn=epoch）：")
display(sel)
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.6))
w = 0.2
for i, r in enumerate(res):
    ax.bar(np.arange(5) + (i - 1.5) * w, r["fold_rho"], w, label=r["name"])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(5)); ax.set_xticklabels([f"F{i}\n{desc.val_start[i]:%Y-%m}" for i in range(5)])
ax.set_ylabel("Pearson rho"); ax.set_title("Single models: per-fold OOF Pearson (x sigma)"); ax.legend(ncol=4)
plt.tight_layout(); plt.show()
""")

md(r"""
## Module 4：集成融合与后处理

1. **标准化**：每个单元（验证块 / test）用其训练期**最后 30 天（ref 段）**的预测均值和标准差做 z-score —— 不使用验证块 / test 自身的统计量。
2. **权重**：SLSQP 在 OOF 上最大化拼接 OOF ρ，非负、和为 1。
3. **σ 缩放**：输出 = 融合 z × σ_eff^p，σ_eff = min(σ, c × 过去 30 天 σ 中位数)；(p, c) 在 OOF 网格上与权重联合选择。
4. **±3σ 截断**：阈值来自 ref 段；"final" 模式截断最终输出，"z" 模式先截断融合 z 再乘 σ，二者在 OOF 上择优。
5. **Walk-forward 检验**：第 k 折的选择只用第 0…k−1 折，得到不偏的融合分数。
""")

code(r"""
ens = joblib.load(OUT_DIR / "ensemble_result.pkl")
display(Markdown(results_to_markdown(ens["rows"])))
display(Markdown(results_to_markdown([ens["wf"]])))
b = ens["best"]
print("全 OOF 选出的权重:", dict(zip(names, np.round(b["w"], 3))), f"  σ 幂次 p={b['p']}, cap={b['cap']}")
""")

code(r"""
labels = ["Ridge", "CNN-GRU", "LightGBM", "CatBoost", "Equal blend", "Opt. weights",
          "+ sigma^p", "+ clip (final)", "+ clip (z) FINAL"]
rows = ens["rows"]
order = [2, 3, 0, 1, 4, 5, 6, 7, 8]
mean = [rows[i]["mean"] for i in order]; mms = [rows[i]["mean_minus_std"] for i in order]
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(order))
ax.bar(x - 0.2, mean, 0.4, label="fold mean rho"); ax.bar(x + 0.2, mms, 0.4, label="mean - std")
ax.axhline(ens["wf"]["mean"], ls="--", color="gray", label=f"walk-forward final ({ens['wf']['mean']:+.4f})")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_title("From single models to the final ensemble (OOF)"); ax.legend(); plt.tight_layout(); plt.show()
""")

md("## Module 5：交付物与自检")

code(r"""
from gemini_idea.config import ROOT, SAMPLE_SUB, TEST_ROWS
sub = pd.read_csv(ROOT / "submissions" / "gemini" / "submission.csv")
sample = pd.read_csv(SAMPLE_SUB)
checks = {
    "行数 = 2,881": len(sub) == TEST_ROWS,
    "列名与 sample 一致": list(sub.columns) == list(sample.columns),
    "时间戳与 sample 一致": (sub.Timestamp == sample.Timestamp).all(),
    "无 NaN / Inf": bool(np.isfinite(sub.Prediction).all()),
    "标准差 > 0": sub.Prediction.std() > 0,
}
display(pd.Series(checks, name="通过"))
bundle = joblib.load(ROOT / "submissions" / "gemini" / "model.pkl")
print("model.pkl 内容:", list(bundle.keys()))
print("融合权重:", bundle["blend_weights"], "| σ 幂次:", bundle["sigma_power"], "| cap:", bundle["sigma_cap"],
      "| 截断模式:", bundle["clip_mode"])
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(pd.to_datetime(sub.Timestamp), sub.Prediction, lw=0.6)
ax.axvline(pd.to_datetime(sub.Timestamp[len(sub) // 2]), color="r", ls="--", label="public | private")
ax.set_title("Test-period predictions"); ax.legend(); plt.tight_layout(); plt.show()
""")

md("### Top-20 特征重要性（最终 LightGBM gain / CatBoost PredictionValuesChange，各自归一化）")
code(r'display(Image(filename=str(REPORT_DIR / "feature_importance_top20.png"), width=650))')

md(r"""
## 事后测试期评分（不参与任何选择）

test.csv 含测试期 OHLCV，因此前 2,880 行的真实 Target 可以由 Close 推出。以下分数**在所有设计确定之后**计算，仅用于诊断，没有反馈到任何参数。
""")

code(r"""
te = pd.read_csv(ROOT / "test.csv", parse_dates=["Timestamp"])
yt = np.log(te.Close.shift(-1) / te.Close).to_numpy()
half = len(te) // 2
subs = {"gemini_idea": sub.Prediction.to_numpy(),
        "segment_A (main)": pd.read_csv(ROOT / "submissions" / "submission_segment_A.csv").Prediction.to_numpy()}
tail = 12   # 最后 3 小时（11-15 00:00–03:15 的极端波动段）
tab = pd.DataFrame({k: {"公榜（前半）": pearson(yt[:half], p[:half]),
                         "私榜（后半）": pearson(yt[half:], p[half:]),
                         "私榜（去掉最后 3 小时）": pearson(yt[half:-tail], p[half:-tail]),
                         "全测试期": pearson(yt, p)} for k, p in subs.items()}).T
display(tab.round(4))
""")

code(r"""
def contrib(y, p):
    m = np.isfinite(y)
    y, p = y[m], p[m]
    yc, pc = y - y.mean(), p - p.mean()
    return np.cumsum(yc * pc) / (np.linalg.norm(yc) * np.linalg.norm(pc))
fig, ax = plt.subplots(figsize=(10, 3.4))
ts = te.Timestamp[half:][np.isfinite(yt[half:])]
for k, p in subs.items():
    ax.plot(ts, contrib(yt[half:], p[half:]), label=k)
ax.set_title("Private half: cumulative contribution to Pearson rho"); ax.legend(); plt.tight_layout(); plt.show()
""")

md(r"""
## 问题与结论

| # | 问题 | 证据 | 影响 |
|---|---|---|---|
| 1 | **融合退化为单模** | 全 OOF 上 SLSQP 给 CatBoost 权重 1，其余 0；walk-forward 早期折还分配给 Ridge / NN | 异构融合未起到降低方差的作用，最终提交本质上是 CatBoost |
| 2 | **OOF 与测试期差距大** | OOF ρ +0.041、walk-forward 均值 +0.032；事后私榜仅 +0.002，公榜 +0.016 | 30 天测试期噪声很大，但新方案在私榜明显弱于 segment_A |
| 3 | **私榜被最后 3 小时的极端行情拖垮** | 去掉 11-15 00:15–03:15 这 12 根后，本方案私榜为 +0.028；算上它们只剩 +0.002，说明这一段方向判断错误且幅度大（σ² 放大）。segment_A 同一段贡献为正（+0.044 → +0.087） | 私榜高度依赖极少数极端 K 线，单一方案的私榜分数不稳定 |
| 4 | **±3σ 截断在 OOF 上有代价** | 截断前 +0.0497 → z 模式 +0.0413 → final 模式 +0.0279 | 截断是规范要求，已在两种做法中按 OOF 择优 |
| 5 | **LightGBM 轮数触顶** | 多数折选到 2000 轮上限（lr 0.02，强正则） | 可能欠拟合，可提高上限或学习率 |
| 6 | **NN 不稳定** | 各折选出的 epoch 从 1 到 12，F3 为负 | 负 Pearson 损失按 batch 计算，信号弱时梯度噪声大 |

**关于后续修改**：测试期分数已经被看过，若再根据它调整设计就是对测试集过拟合。可行的改进应当只以 CV 为依据，例如：

- 融合目标改为"各折 ρ 均值 − 标准差"，或给每个模型设置最低权重，避免退化为单模；
- 提高 LightGBM 轮数上限；
- NN 使用多种子平均或更大 batch 以降低梯度噪声。
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, OUT)
print("written", OUT)
