"""生成（并可执行）notebooks/row_p_pipeline.ipynb —— 从零端到端复现备选方案 Row P。

    python gemini_idea/build_notebook.py             # 只生成 notebook（无输出）
    python gemini_idea/build_notebook.py --execute   # 生成并执行（4 核约 35 分钟），保存带输出的版本

notebook 只依赖仓库中的 train.csv.zip、test.csv、sample_submission.csv，
所有中间结果都在执行过程中重新生成到 outputs/gemini/。
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "row_p_pipeline.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# gemini-idea：15 分钟 BTC 对数收益预测 —— 端到端复现（最终方案 Row P）

**任务**：预测 $Target_t = \ln(Close_{t+1}/Close_t)$，指标为 Pearson ρ（test 2,881 根，前 15 天公榜、后 15 天私榜）。

本 notebook **从零开始**完整运行整条管线，只使用仓库中的 `train.csv.zip`、`test.csv`、`sample_submission.csv`：

```
train.csv.zip + test.csv ──► 按时间拼接 ──► 77 个因果特征（72 第一版 + 5 体制交互）+ 15 项未来篡改测试
  ──► 5 折 purged / embargoed 时序 CV（embargo 96 根）
  ──► 5 个模型：LightGBM · CatBoost · CNN-GRU（72 特征，标签 ±8） · Ridge（77 特征，±5） · regime_ridge（12 特征，±5）
  ──► ref 段标准化 ──► walk-forward SLSQP 风险调整融合（p ≤ 1） ──► ±3σ 截断 ──► submissions/gemini/submission.csv
```

- **零未来信息**：所有特征只用 `shift(+k)` / 向后看的 `rolling` / `ewm`；源码静态扫描 + 篡改测试（把某行之后的数据改成 NaN / 随机噪声 / 截断，之前的特征必须逐位不变）。
- **可复现**：`SEED = 42` 在 `gemini_idea/config.py` 统一固定（random / numpy / torch / LightGBM / CatBoost）。
- 运行时间：4 核 CPU 约 35 分钟（训练占绝大部分）。
""")

code(r"""
import os, sys, time, hashlib
sys.path.insert(0, os.path.abspath("."))
from gemini_idea.config import SEED, OUT_DIR, REPORT_DIR, set_global_seed   # 种子统一在此固定
set_global_seed(SEED)

import numpy as np, pandas as pd, joblib
import lightgbm, catboost, sklearn, torch, scipy
from IPython.display import Markdown, display, Image
pd.set_option("display.width", 200)
print(f"SEED = {SEED}")
print("versions:", {m.__name__: m.__version__ for m in [np, pd, lightgbm, catboost, sklearn, torch, scipy]})
T0 = time.time()
""")

md(r"""
## Module 1 + 2：数据拼接、因果特征与防泄露自检

`run_features` 会：解压 `train.csv.zip` → 与 `test.csv` 按时间拼接（断言严格递增、等间隔 15 分钟）→ 计算 77 个特征（30 天因果 z-score，统计量 `shift(1)`，±5 截断）→ 在 test 起点切回 → 运行**源码静态扫描**与 **15 项未来篡改测试**（5 个时点 × NaN / 随机噪声 / 截断）。任何一项失败都会抛出 AssertionError。
""")

code(r"""
from gemini_idea import run_features
run_features.main([])
""")

code(r"""
rep = (REPORT_DIR / "feature_report.md").read_text(encoding="utf-8")
display(Markdown(rep.split("## 防泄露自检")[1].split("## CV 切分")[0]))
tamper = [l for l in rep.split("## 防泄露自检")[1].split("## CV 切分")[0].splitlines() if l.startswith("| 20")]
assert len(tamper) == 15 and all("| True" in l for l in tamper), "防泄露自检未全部通过"
print("15 项未来篡改测试全部通过（mismatched_cols == 0）")
""")

md(r"""
## Module 1：Purged & Embargoed 时序交叉验证

训练期最后 450 天切成 5 个 90 天验证块，扩展窗口训练；每折先 purge（标签触及验证期的样本）再空出 96 根（24 小时）embargo。超参（轮数 / α / epoch）只在**训练折内部最后 90 天**上选择，验证块从不参与任何选择。
""")

code(r"""
from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit
from gemini_idea.train import load_frames
full, train_df, test_df, cols = load_frames()
splitter = PurgedEmbargoTimeSeriesSplit()
display(splitter.describe(train_df["Timestamp"]))
print(f"训练期 2017 起 {len(train_df):,} 行；test {len(test_df):,} 行；特征 {len(cols)} 个")
""")

md(r"""
## Module 3：训练 5 个模型（约 30 分钟）

| 模型 | 特征 | 训练标签 | 设置 |
|---|---|---|---|
| LightGBM | 第一版 72 个 | clip(Target/σ, ±8) | Huber，lr 0.02，max_depth 4，15 叶，min_child_samples 2000，colsample 0.6 |
| CatBoost | 第一版 72 个 | ±8 | Huber，lr 0.03，depth 4，Depthwise，min_data_in_leaf 2000，rsm 0.6 |
| CNN-GRU | 第一版 72 个（过去 16 根序列） | ±8 | 因果 Conv1d → GRU(32) + 线性跳连，损失 = −Pearson |
| Ridge | 72 + 5 交互 = 77 个 | ±5 | 折内 Winsorize + StandardScaler，α ∈ {10…10⁵} |
| regime_ridge | 12 个体制 / 微观结构特征 | ±5 | α ∈ {10³, 10⁴, 10⁵, 5×10⁵} |
""")

code(r"""
from gemini_idea import train
train.main([])
""")

code(r"""
display(Markdown((REPORT_DIR / "model_scores.md").read_text(encoding="utf-8").split("## 各折")[0]))
""")

md(r"""
## Module 4 + 5：walk-forward 融合、后处理与交付

1. 每个单元（验证块 / test）用其训练期**最后 30 天（ref 段）**的预测做标准化，不使用验证块 / test 自身的统计量。
2. SLSQP 最大化 $J = \mathrm{mean}(\rho_{fold}) - 0.75\,\mathrm{std}(\rho_{fold}) - 0.05\sum (w-w_{prior})^2$，家族权重区间 cat 0.20–0.45、lgb 0.20–0.40、ridge 0.10–0.30、regime_ridge 0.10–0.30、nn 0–0.12。
3. 输出 = 融合 z × σ_eff^p，p ∈ {0, 0.3, 0.5, 0.7, 1.0}；±3σ 截断阈值来自 ref 段。
4. **walk-forward 检验**：第 k 折的权重 / p / 截断模式只用第 0…k−1 折选择。
""")

code(r"""
from gemini_idea import ensemble
ensemble.main()
""")

code(r"""
res = joblib.load(OUT_DIR / "ensemble_result.pkl")
wf = res["wf"]
display(Markdown("| | F1 | F2 | F3 | F4 | 均值 | 均值−标准差 | 拼接 ρ |\n|---|---|---|---|---|---|---|---|\n"
                 "| walk-forward（Row P） | " + " | ".join(f"{v:+.4f}" for v in wf["fold_rho"])
                 + f" | {wf['mean']:+.4f} | {wf['mean_minus_std']:+.4f} | {res['wf_pooled']:+.4f} |"))
print("融合权重:", {k: round(float(v), 4) for k, v in zip(res["names"], res["best"]["w"])},
      "| σ 幂次 p =", res["best"]["p"], "| cap =", res["best"]["cap"], "| 截断模式:", res["clip_mode"])
""")

code(r"""
from gemini_idea.config import ROOT, SAMPLE_SUB, TEST_ROWS
sub_path = ROOT / "submissions" / "gemini" / "submission.csv"
sub, sample = pd.read_csv(sub_path), pd.read_csv(SAMPLE_SUB)
checks = {
    "行数 = 2,881": len(sub) == TEST_ROWS,
    "列名与 sample 一致": list(sub.columns) == list(sample.columns),
    "时间戳与 sample 一致": bool((sub.Timestamp == sample.Timestamp).all()),
    "无 NaN / Inf": bool(np.isfinite(sub.Prediction).all()),
    "标准差 > 0": bool(sub.Prediction.std() > 0),
}
display(pd.Series(checks, name="通过"))
assert all(checks.values())

# 参考值：开发环境中生成的 Row P 提交文件与 walk-forward 指标（不同机器 / 库版本下可能有浮点级差异）
REF_MD5 = "63426ac4f4cd50b01c53aa38fe89edac"
md5 = hashlib.md5(sub_path.read_bytes()).hexdigest()
print(f"submission.csv md5 = {md5}；与参考文件逐字节一致：{md5 == REF_MD5}")
print(f"walk-forward 与参考一致（均值 +0.0273 / 均值−标准差 +0.0178 / 拼接 +0.0313）："
      f"{(round(wf['mean'], 4), round(wf['mean_minus_std'], 4), round(res['wf_pooled'], 4)) == (0.0273, 0.0178, 0.0313)}")
print(f"总运行时间 {(time.time() - T0) / 60:.1f} 分钟")
""")

md("### Top-20 特征重要性（最终 LightGBM gain / CatBoost PredictionValuesChange，各自归一化）")
code(r'display(Image(filename=str(REPORT_DIR / "feature_importance_top20.png"), width=650))')

md(r"""
## 附：消融历史（只读）

最终方案是在 6 轮 walk-forward 消融后选定的（见 `results/gemini/ablation.md`）。这些实验的中间产物不入库，此处只展示记录。
""")
code(r'display(Markdown((REPORT_DIR / "ablation.md").read_text(encoding="utf-8")))')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    if args.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
