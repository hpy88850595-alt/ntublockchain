# v6（外部模型源码，未修改）

来源：用户提供的 `forecast_v6_reproduction.zip`（`forecast.py`、`forecast_v4.py`、`forecast_v6.py`，原样收录）。
`btc_model/final_pipeline.py` 导入其中的 `features()` 与 `forecast_v6.predict()`，作为最终融合的第 4 个成员。

- 模型：30 个波动率归一化特征；最近 2 年训练的 HistGradientBoosting；
  0.5 × 原始 + 0.25 × 方向对称 + 0.25 × 列采样方向对称（种子 11、73）；输出 × 滚动波动率。
- 原作者使用的库版本见 `requirements_original.txt`（pandas 2.2.3、scikit-learn 1.8.0）。本仓库在
  `requirements.txt` 的版本下运行，测试期预测与原版 `submission_v6` 的相关系数约 0.99（HGB 的实现细节随版本略有变化）。
- 完整的逻辑说明见 `docs/v6_workflow.md`。
