# forecast v6 —— BTC 15 分钟对数收益预测：工作流程说明

> 本文档根据 `forecast_v6_reproduction.zip` 中的源码整理（`forecast.py`、`forecast_v4.py`、`forecast_v6.py`、
> `validation_v6.txt`、`requirements.txt`），说明 v6 从原始数据到提交文件的完整逻辑。

---

## 1. 一句话概括

用约 30 个**按滚动波动率归一化**的价量特征，训练几个很小、强正则的 `HistGradientBoostingRegressor`（只用最近 2 年数据），
其中一部分模型做了**方向对称增强**（把方向性特征和标签同时取反后一起训练），最后按固定权重融合、乘以波动率得到预测。

最终公式（把 v4 展开后）：

```
v6 = 0.50 × 原始 HGB  +  0.25 × 对称 HGB  +  0.25 × 对称 HGB（列采样 0.65，2 个种子平均）
```

---

## 2. 文件结构与依赖关系

```
forecast.py        基础模块：读数据 read_data()、特征 features()、Pearson pearson()
                   （它自己的 main 是 v1：Ridge 1 年 / 3 年 + HGB 2 年，v6 不用这部分）
forecast_v4.py     predict()：原始 HGB + 对称 HGB → "50% symmetric"
forecast_v6.py     入口：在 v4 基础上再加 2 个列采样对称 HGB → v6；24 折验证；写 submission_v6.csv
validation_v6.txt  v6 运行时打印的 24 折验证记录
requirements.txt   numpy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0、threadpoolctl
```

调用关系：`forecast_v6.py` → 导入 `forecast.features / pearson / read_data` 与 `forecast_v4.predict`。

---

## 3. 总体流程

```mermaid
flowchart TD
    A["课程 ZIP 或解压目录<br/>train.csv · test.csv · sample_submission.csv"] --> B["read_data()"]
    B --> C["拼接 train（去掉 Target）+ test<br/>检查：15 分钟连续、模板时间戳 = test 时间戳"]
    C --> D["features()<br/>30 个特征 + 滚动波动率 scale"]
    D --> E["构造镜像矩阵 reflected<br/>21 个方向性特征 × (−1)"]
    E --> F["24 个 30 天验证块（walk-forward）<br/>每块：训练最近 2 年 → 预测该块"]
    F --> G{"v6 是否在 last_12、last_6、all_24<br/>三项上都优于 v4？"}
    G -- 是 --> H["用测试期前最近 2 年训练<br/>预测 2,881 根 test K 线"]
    G -- 否 --> X["直接返回（不写文件）"]
    H --> I["submission_v6.csv"]
```

---

## 4. 数据读取与检查（`forecast.read_data` + `main`）

1. 输入可以是课程 ZIP，也可以是已解压的目录；读取 `train.csv`、`test.csv`、`sample_submission.csv`。
2. `bars = concat(train.drop("Target"), test)`：按时间拼接，test 开头的特征可以使用 train 末尾的历史。
3. 断言相邻 K 线间隔恰好 15 分钟（无缺口、严格升序）。
4. 断言提交模板列名为 `Timestamp, Prediction`，且时间戳与 test 完全一致。
5. 标签 `target = train.Target`（即 `ln(Close[t+1] / Close[t])`）。

---

## 5. 特征工程（`forecast.features`）

所有计算都是向后看的（`diff`、`shift(+k)`、`rolling`），只用当前及之前的 K 线。

**波动率尺度**

```
ret   = ln(Close).diff()
scale = sqrt(rolling_mean(ret², 96, min_periods=12))，下限 0.0003   # 约 1 天的已实现波动率
```

### 5.1 方向性特征（21 个，镜像时取反）

| 特征 | 定义 | 数量 |
|---|---|---|
| `body` | (ln C − ln O) / scale | 1 |
| `gap` | (ln O − ln C₋₁) / scale | 1 |
| `position` | (2·ln C − ln H − ln L) / (ln H − ln L)，取值 [−1, 1] | 1 |
| `ret_lag_{0,1,2,3,4,8,12}` | 第 k 根之前的收益 / scale | 7 |
| `momentum_{4,12,24,48,96,288}` | (ln C − ln C₋w) / (scale·√w) | 6 |
| `{body,gap,position,ret_lag_0,momentum_4}_volume` | 上述特征 × clip(相对成交量, −3, 3) | 5 |

方向性特征先截断到 ±8，缺失值填 0。相对成交量 = ln(1+V) − 过去 96 根的中位数。

### 5.2 非方向性特征（9 个，镜像时不变）

| 特征 | 定义 |
|---|---|
| `range` | (ln H − ln L) / scale，截断到 [0, 10] |
| `relative_volume` | ln(1+V) − 过去 96 根中位数 |
| `log_volatility` | ln(scale) |
| `volatility_{4,16,288}` | 过去 w 根收益的均方根 / scale（短 / 中 / 长期波动率比） |
| `utc_sin`、`utc_cos` | 一天内时刻的正余弦编码 |
| `weekend` | 是否周末 |

共 **30 个特征**，最后缺失值统一填 0。

---

## 6. 模型

### 6.1 共同设置

- 训练窗口：预测起点 `stop` 之前**最近 730 天**（2 年）。
- **Purge**：训练集截止到 `stop − 1`（不含）——第 `stop − 1` 行的标签用到了 `stop` 时刻的收盘价，所以剔除。
- 训练标签：`clip(Target / scale, −5, 5)`（波动率归一化）。
- 预测输出：`模型预测 × scale`（只乘一次方的波动率）。
- 模型：`HistGradientBoostingRegressor`，90 轮、学习率 0.045、最多 7 个叶子、L2 = 12、不早停。

### 6.2 三个组成部分

| 组成 | 训练数据 | 关键参数 | 预测 |
|---|---|---|---|
| **原始 HGB** | (x, y) | min_samples_leaf 600，random_state 42 | f(x) |
| **对称 HGB**（v4） | (x, y) ∪ (x_mirror, −y) | min_samples_leaf 1200（数据翻倍，叶子样本数同比翻倍） | ½ (f(x) − f(x_mirror)) |
| **列采样对称 HGB**（v6 新增） | 同上 | 另加 max_features 0.65；种子 11、73 各训练一次取平均 | ½ (f(x) − f(x_mirror)) |

**方向对称增强**：`x_mirror` 是把 21 个方向性特征取反后的特征矩阵。在原始与镜像数据上一起训练，并用
½ (f(x) − f(x_mirror)) 预测，可以保证"行情镜像 → 预测反号"。这样模型学不到"只依赖市场状态、与方向无关"的偏差
（例如"高波动时就预测上涨"）。这类规律在牛熊切换时最容易失效。

### 6.3 融合

```
v4 = 0.5 × 原始 + 0.5 × 对称
v6 = 0.5 × v4 + 0.25 × 原始 + 0.25 × 列采样对称
   = 0.50 × 原始 + 0.25 × 对称 + 0.25 × 列采样对称
```

权重是固定值，没有在验证集上搜索。

---

## 7. 验证与选择规则

### 7.1 验证切分

- 24 个连续的 30 天验证块（2,880 根），最后一块结束于训练集倒数第 2 行（最后一行的标签用到了 test 第一根收盘价，所以不用）。
- 每个块都**单独重新训练**：用该块开始前最近 2 年的数据，purge 1 行。
- 指标：每块的 Pearson ρ。汇总四个统计量：`first_12`（前 12 块均值）、`last_12`、`last_6`、`all_24`。

### 7.2 两级选择

1. **v4**（`forecast_v4.py`）：在 original、25% symmetric、50% symmetric、symmetric 中，按 `first_12` 选挑战者（排除 original）。选中的是 **50% symmetric**。
2. **v6**（`forecast_v6.py`）：只有当 v6 在 `last_12`、`last_6`、`all_24` **三项都优于** v4 时才采用。否则函数直接返回，**不写提交文件**。

### 7.3 验证结果（`validation_v6.txt`）

| 模型 | first_12 | last_12 | last_6 | all_24 |
|---|---|---|---|---|
| v4 | +0.04375 | +0.00234 | +0.00826 | +0.02305 |
| v6 | +0.04352 | +0.00289 | +0.00858 | +0.02320 |

v6 在后三项上都略高于 v4，因此被采用。但 v6 相对 v4 只多 0.0002–0.0006，属于噪声范围。

---

## 8. 最终预测

```
predict(x, reflected, scale, target, stop = n_train, end = n_train + 2,881)
```

用测试期开始前最近 2 年的训练数据重新训练全部组成部分，预测 2,881 根 test K 线；检查行数、有限值、非常数后写入
`submission_v6.csv`（列 `Timestamp, Prediction`）。

---

## 9. 运行方法

```bash
pip install -r requirements.txt
```
```bash
python forecast_v6.py <课程ZIP或解压目录> --output submission_v6.csv
```

- 三个 `.py` 文件需放在同一目录（v6 会导入 `forecast` 与 `forecast_v4`）。
- 线程数通过 `threadpoolctl` 限制为 4。
- 计算量：24 个验证块 + 1 次最终训练，每次 4 个 HGB（原始、对称、2 个列采样对称），共约 100 次小模型训练，普通 CPU 上几分钟到十几分钟。

---

## 10. 防泄露与可复现性

**做得好的**
- 特征全部向后看：只用 `diff`、`shift(+k)`、`rolling`，没有负偏移、居中窗口或向后填充。
- 训练集与评估块之间 purge 1 行，并且排除了标签依赖 test 收盘价的最后一行训练样本。
- 预测不使用测试窗口自身的统计量做标准化，只乘以因果的 scale。
- HGB 固定 `random_state`（42、11、73），结果可复现。

**需要注意的**
- 只 purge 1 行，没有 24 小时（96 根）的 embargo 隔离期。
- 融合权重（0.5 / 0.25 / 0.25）是手设的，没有用验证集选择。
- 如果 v6 没有在三项上都胜过 v4，`main` 会直接返回且不生成提交文件。

---

## 11. 与本仓库方案的对比（参考）

| 指标 | v6 | segment_A（本仓库最终提交） |
|---|---|---|
| 24 × 30 天验证，全部均值 | +0.0232 | +0.0521 |
| 最近 6 个验证块均值 | +0.0086 | +0.0286 |
| 测试期公榜 / 私榜（事后，仅供参考） | +0.0432 / +0.0907 | +0.0017 / +0.0883 |

两套 24 折切分几乎重合（都从 2024-10 开始）。按训练期验证，segment_A 明显更强；在这次 30 天测试期里，v6 两个半期都更高。
私榜去掉最后约 3 小时的极端行情后，v6 仍有 +0.063，segment_A 为 +0.041，说明 v6 的预测不依赖少数极端 K 线。

把 v6 的两个核心做法（方向对称增强、σ 一次方）移植到 segment_A 的实验见 `results/symmetry_cv.md`：在 segment_A 的 24 折 CV 上都没有通过采用规则。
