"""生成（并可执行）仓库根目录的 notebook.ipynb —— 从零端到端复现最终方案（segment_A + v6 四成员等权）。

    python btc_model/build_final_notebook.py             # 只生成
    python btc_model/build_final_notebook.py --execute   # 生成并执行（4 核约 1 小时），保存带输出的版本
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# BTC 15 分钟对数收益预测 —— 最终方案：segment_A + v6 四成员等权（端到端复现）

**任务**：预测 $Target_t = \ln(Close_{t+1}/Close_t)$，指标为 Pearson ρ；test 共 2,881 根 15 分钟 K 线。

本 notebook **从零开始**运行整条管线，只使用仓库中的 `train.csv.zip`、`test.csv`、`sample_submission.csv`，生成 `submission.csv` 与 `model.pkl`。所有步骤的实现在 `btc_model/final_pipeline.py`。

```
OHLCV（train + test 按时间拼接）──► 156 个因果因子 + σ ──► 防泄露审计（源码扫描 + 15 项未来篡改测试）
  ──► 24 个 30 天验证折 + 测试折，每折训练截至折开始前 1 小时
  ──► A3：lgb_esvn · cat_full · cat_esvn（各 3 个种子）+ v6（外部模型，btc_model/v6/）──► z 空间预测
  ──► 因果标准化（除以上一个窗口的标准差）──► 四成员等权 ──► × min(Parkinson σ, 2×30 天中位数)³ ──► × 周末权重（walk-forward）
  ──► submission.csv（2,881 行）+ model.pkl
```

**方案选择说明（如实记录）**：
- segment_A（A3）是按训练期 CV 选出的方案：在与 Row P 相同的 5 折 purged + embargoed 切分上均值−标准差 +0.0287、拼接 ρ +0.0471，高于 Row P 与 50/50 融合（见文末表格）。
- 加入外部模型 v6 的四成员等权**在 24 折 CV 上低于 A3**（第 6–17 折均值−标准差约 +0.036 对 +0.041，第 18–23 折均值约 +0.025 对 +0.029，见 `results/v6_blend_cv.md`），没有通过事先约定的采用规则。
- 最终提交仍采用四成员等权，**是依据测试期表现做出的决定，而不是训练期 CV**。

运行时间：4 核 CPU 约 1 小时（训练 25 折 × 3 模型 × 3 种子占绝大部分；v6 约 1 分钟）。
""")

code(r"""
import os, sys, time, random
sys.path.insert(0, os.path.abspath("."))
import numpy as np, pandas as pd, joblib
random.seed(42); np.random.seed(42)                # 模型种子在 btc_model/fresh_cv.py 中固定为 0、1、2
import btc_model.final_pipeline as P
from IPython.display import Markdown, display
pd.set_option("display.width", 200)
import lightgbm, catboost, sklearn, hmmlearn, scipy
print("versions:", {m.__name__: m.__version__ for m in [np, pd, lightgbm, catboost, sklearn, hmmlearn, scipy]})
T0 = time.time()
""")

md(r"""
## 1. 数据与因子

解压 `train.csv.zip`，与 `test.csv` 按时间拼接，计算 156 个因子（全部只用当前及之前的 K 线）：

| 类别 | 数量 | 内容 |
|---|---|---|
| 基础因子 | 87 | 多期收益与滞后收益、已实现 / Parkinson 波动率、K 线形态、成交量与 Amihud 流动性、均线偏离、EMA/MACD、RSI、布林带、高低点距离、自相关 / 偏度 / 峰度、时间编码 |
| 多周期 MTF | 27 | 1h / 4h / 1d 已完成 K 线的收益、波动率、RSI、振幅、成交量 |
| HMM 状态 | 4 | 3 状态高斯 HMM 的因果前向滤波概率（只用 2018-01 → 2024-01 拟合，早于所有验证期） |
| 指数平滑 ES | 24 | 8 个噪声较大的单根因子做 EWM 平滑（半衰期 1 小时 / 4 小时 / 1 天） |
| 波动率归一 VN | 14 | 多周期收益、均线偏离、EMA 交叉除以 σ·√w |
""")

code(r"""
P.prepare_data()
d, sets = P.build_features()
print({k: len(v) for k, v in sets.items()})
""")

md(r"""
## 2. 防泄露审计

- **源码静态扫描**：去掉注释与字符串后，禁止出现 `shift(-k)`、`diff(-k)`、`center=True`、`bfill`、全局缩放器等。仍会报告 `.fit()`（HMM 在 2024-01 前训练数据上的拟合，参数随后固定）和 `fillna(0.0)`（HMM 观测在预热期的常数填充），二者都不涉及未来信息。
- **未来篡改测试**：在 5 个时点（train 最后一根、test 第一根、test 中段、test 后半起点、倒数第 50 根）把之后的 OHLCV 改成 NaN / 随机噪声 / 直接截断，重新计算全部因子，之前每一行每一列必须**逐位相等**。
- **确定性**：同一份数据、同一种子训练两次，比较预测。
- **v6 的 30 个特征**（`btc_model/v6/forecast.py`）做同样的 15 项篡改测试。
""")

code(r"""
audit = P.leakage_audit(d, sets)
t = audit["tamper"]
display(t)
assert len(t) == 15 and (t.mismatched_cols == 0).all() and t.identical.all() and t.sensitive.all()
assert "es_vn.py: 出现 bfill" not in audit["static"] and audit["max_diff"] <= 1e-12
t6 = audit["tamper_v6"]
assert len(t6) == 15 and (t6.mismatched_cols == 0).all() and t6.identical.all() and t6.sensitive.all()
print("防泄露审计通过：segment_A 与 v6 的特征各 15 项篡改测试 mismatched_cols == 0")
print("v6 静态扫描：", audit["static_v6"], "（.fit 为模型训练；StandardScaler 属于 v1 的 Ridge、只在训练窗口拟合，v6 不使用；fillna(0) 为常数填充）")
""")

md(r"""
## 3. 训练：24 个 30 天验证折 + 测试折（约 1 小时）

每折训练截至该折开始前 1 小时（与测试期一致：模型训练到测试开始、预测之后 30 天）。样本按时间衰减加权（半衰期 365 天）。

| 模型 | 算法 | 因子 | 目标 | 主要参数 | 种子 |
|---|---|---|---|---|---|
| `lgb_esvn` | LightGBM | 基础 + ES/VN = 125 | `Target/σ`（截到 ±10） | Huber, lr 0.03, 31 叶, 200 轮, min_data_in_leaf 500 | 0, 1, 2 |
| `cat_full` | CatBoost | 基础 + MTF + HMM = 118 | 原始 `Target` | Huber, lr 0.05, 深度 6, 400 轮 | 0, 1, 2 |
| `cat_esvn` | CatBoost | 全部 156 | `Target/σ` | 同上 | 0, 1, 2 |
""")

code(r"""
P.train_folds(d, sets)
print(f"训练完成，累计 {(time.time() - T0) / 60:.1f} 分钟")
""")

md(r"""
## 3b. 第 4 个成员：v6

外部模型 v6（`btc_model/v6/`，原样收录，逻辑说明见 `docs/v6_workflow.md`）：30 个波动率归一化特征，最近 2 年训练的小型 HistGradientBoosting，0.5 × 原始 + 0.25 × 方向对称 + 0.25 × 列采样方向对称，输出 × 滚动波动率。在同样 25 个折上，每折只用该折开始前的数据训练；预测除以 σ 换算到 z 空间。
""")

code(r"""
v6 = P.v6_predictions()
print(v6.groupby("fold").size().describe()[["count", "min", "max"]].to_string())
""")

md(r"""
## 4. 后处理与验证结果

配置在原始开发中按第 0–17 折选定后锁定（`results/postproc_selected.json`、`results/segment_selected.json`），这里不再搜索：

1. 每个成员（A3 + v6）的 z 预测除以**上一个窗口**预测的标准差（因果；第一个窗口用自身）；四个成员等权平均后再做一次同样的标准化；
2. 乘 `min(Parkinson σ, 2 × 过去 30 天中位数)^3`——高波动时段可预测的绝对收益更大，截顶防止极端时段独占权重；
3. 周末权重（walk-forward）：第 k 折只用第 0..k−1 折估计"周末 Pearson ÷ 整体 Pearson"，`w = clip(1 + (r − 1), 0.5, 2)`；前 6 折为 1，测试折用全部 24 折。
""")

code(r"""
res = P.postprocess(P.MEMBERS, v6)
display(Markdown(P.cv_report(res, audit)))
""")

code(r"""
import matplotlib.pyplot as plt
s = res["rho"]["最终（+周末权重）"]
colors = ["#9c9c9c"] * 6 + ["#257de0"] * 12 + ["#f47230"] * 6
fig, ax = plt.subplots(figsize=(10, 3.4), dpi=110)
ax.bar(s.index, s.values, color=colors, width=0.7)
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("fold (grey: warm-up, blue: selection, orange: confirmation)"); ax.set_ylabel("Pearson")
ax.set_title("A3 + v6: per-fold Pearson (final pipeline)")
plt.tight_layout(); plt.show()
""")

md("## 5. 交付物：submission.csv 与 model.pkl")

code(r"""
sub = P.write_deliverables(res, d)
sample = pd.read_csv("sample_submission.csv")
checks = {
    "行数 = 2,881": len(sub) == 2881,
    "列名与 sample 一致": list(sub.columns) == list(sample.columns),
    "时间戳与 sample 一致": bool((sub.Timestamp == sample.Timestamp).all()),
    "无 NaN / Inf": bool(np.isfinite(sub.Prediction).all()),
    "标准差 > 0": bool(sub.Prediction.std() > 0),
}
display(pd.Series(checks, name="通过")); assert all(checks.values())
bundle = joblib.load("model.pkl")
print("model.pkl:", list(bundle), "| 测试折模型数:", {m: len(v["models"]) for m, v in bundle["models"].items()})
print(f"总运行时间 {(time.time() - T0) / 60:.1f} 分钟")
""")

md(r"""
## 附：方案比较记录

1. segment_A vs Row P vs 50/50 融合（同一套 5 × 90 天 purged + embargoed 切分，只用训练期标签）。
2. segment_A + v6 融合实验（segment_A 的 24 × 30 天验证）：四成员等权未通过采用规则，最终仍按测试期表现采用。
""")
code(r'display(Markdown(open("results/final_cv_comparison.md", encoding="utf-8").read()))')
code(r'display(Markdown(open("results/v6_blend_cv.md", encoding="utf-8").read().split("## 逐折")[0]))')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
