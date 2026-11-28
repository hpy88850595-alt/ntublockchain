# gemini_idea：15 分钟 BTC 对数收益预测（备选方案 Row P）

```
train.csv.zip + test.csv ──► 77 个因果特征（72 第一版 + 5 体制交互）+ 15 项未来篡改测试
  ──► 5 折 purged / embargoed 时序 CV
  ──► LightGBM · CatBoost · CNN-GRU（72 特征，±8） · Ridge（77 特征，±5） · regime_ridge（12 特征，±5）
  ──► ref 段标准化 ──► walk-forward SLSQP 风险调整融合（p ≤ 1） ──► ±3σ 截断 ──► submission.csv
```

walk-forward（F1–F4，权重只用更早折选择）：均值 **+0.0273**，均值−标准差 **+0.0178**，拼接 ρ **+0.0313**。

## 复现（从零开始，只依赖 train.csv.zip / test.csv / sample_submission.csv）

> 仓库的最终方案是 segment_A（见根目录 README 与 `notebook.ipynb`）。Row P 在同一套 CV 切分上低于 segment_A（`results/final_cv_comparison.md`），保留作对照。

最简单：用 Jupyter 打开并运行 **`notebooks/row_p_pipeline.ipynb`**（4 核约 35 分钟）。

或用命令行：

```bash
pip install -r requirements.txt
python -m gemini_idea.run_features   # Module 1+2：解压数据、77 个特征、防泄露自检（约 20 秒）
python -m gemini_idea.train          # Module 3：5 个模型 × (5 折 + 全量)（4 核约 30 分钟）
python -m gemini_idea.ensemble       # Module 4+5：融合、后处理、交付物（约 10 秒）
```

`SEED = 42` 在 `config.py` 中统一固定（random / numpy / torch / LightGBM / CatBoost）。
在开发环境中，从空的 `outputs/` 重新运行得到的 `submissions/gemini/submission.csv`
与提交版本逐字节一致（md5 `63426ac4f4cd50b01c53aa38fe89edac`）。

`python gemini_idea/build_notebook.py [--execute]` 重新生成 notebooks/row_p_pipeline.ipynb。

## 文件

| 文件 | 内容 |
|---|---|
| `config.py` | 种子、路径、常量 |
| `data.py` | 读取、拼接（严格递增 + 等间隔断言）、在 test 起点切分 |
| `cv.py` | Module 1：`PurgedEmbargoTimeSeriesSplit`（purge 1 + embargo 96）、`evaluate_oof` |
| `features.py` | Module 2：77 个因果特征 |
| `leakage.py` | 防泄露自检：源码扫描 + 未来篡改测试 |
| `models.py` | Module 3：LightGBM / CatBoost / Ridge / regime_ridge / CNN-GRU |
| `train.py` | Module 3 入口：特征路由、inner holdout 选超参、OOF 与 test 预测 |
| `ensemble.py` | Module 4+5：walk-forward 融合、σ 缩放、截断、submission / model.pkl / 报告 |
| `build_notebook.py` | 生成 / 执行 notebooks/row_p_pipeline.ipynb |
| `compare_segment_a.py` | segment_A vs Row P 同切分对比与 segment_A 防泄露审计 |

## 输出

- `submissions/gemini/submission.csv`、`submissions/gemini/model.pkl`
- `results/gemini/feature_report.md`：特征、篡改测试、CV 切分、单因子 IC
- `results/gemini/model_scores.md`：各单模 OOF
- `results/gemini/summary.md`：Baseline → 特征 → 单模 → 融合完整对比 + Top-20 特征重要性
- `results/gemini/ablation.md`：6 轮消融记录（多种子、CV-Bagging、XGBoost、时间衰减、因子精简、
  局部 Pearson 损失、新增微观因子等，均未超过 Row P，已从代码中移除；中间产物不入库）
