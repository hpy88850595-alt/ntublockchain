# gemini_idea：15 分钟 BTC 对数收益预测（Module 1–5）

```
OHLCV（train+test 按时间拼接）──► 68 个因果 z-score 因子 + 4 个日历编码
  ──► 5 折 purged/embargoed CV（LightGBM · CatBoost · Ridge · CNN-GRU[负 Pearson 损失]）
  ──► ref 段标准化 ──► SLSQP 非负权重 ──► × σ_eff^p ──► ±3σ 截断 ──► submission.csv
```

## 复现

```bash
pip install -r requirements.txt torch      # torch 仅 Module 3 的神经网络需要
python -m gemini_idea.run_features         # Module 1+2：特征 + 防泄露自检（约 20 秒）
python -m gemini_idea.train                # Module 3：4 个模型 × (5 折 + 全量)（4 核约 25 分钟）
python -m gemini_idea.ensemble             # Module 4+5：融合、后处理、交付物（约 10 秒）
python -m gemini_idea.posthoc              # 可选：事后测试期评分，不参与任何选择
python gemini_idea/build_notebook.py       # 结果与问题 notebook → notebooks/gemini_idea_results.ipynb
```

`SEED = 42` 在 `config.py` 中统一固定（random / numpy / torch / LightGBM / CatBoost / XGBoost）。

## 文件

| 文件 | 内容 |
|---|---|
| `config.py` | 种子、路径、常量 |
| `data.py` | 读取、拼接（严格递增 + 等间隔断言）、在 test 起点切分 |
| `cv.py` | **Module 1** `PurgedEmbargoTimeSeriesSplit`（purge 1 + embargo 96）、`evaluate_oof`、Markdown 表 |
| `features.py` | **Module 2** 因子定义与因果 z-score |
| `leakage.py` | 防泄露自检：源码扫描 + 未来篡改测试（NaN / 噪声 / 截断，逐位一致） |
| `models.py` | **Module 3** LGB / CatBoost / Ridge / CNN-GRU（负 Pearson 损失） |
| `train.py` | Module 3 入口，inner holdout 选轮数 / α / epoch |
| `ensemble.py` | **Module 4+5** 融合、σ 缩放、截断、submission / model.pkl / 报告 |
| `posthoc.py` | 事后测试期评分 |

## 输出

- `submissions/gemini/submission.csv`、`submissions/gemini/model.pkl`
- `results/gemini/feature_report.md`：特征清单、篡改测试、CV 切分、单因子 IC
- `results/gemini/model_scores.md`：各单模 OOF
- `results/gemini/summary.md`：Baseline → 特征 → 单模 → 融合完整对比表 + Top-20 特征重要性
- `results/gemini/feature_importance_top20.png`
- `results/gemini/posthoc_test.md`：事后测试期分数
