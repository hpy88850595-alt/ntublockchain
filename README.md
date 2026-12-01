# ntublockchain

本仓库包含两部分：

1. **[BTC 15 分钟收益预测模型](#btc-15-分钟收益预测模型)**——Kaggle 课程竞赛 *SC6117 Assignment: Crypto Forecasting* 的建模代码、结果与提交文件。**最终方案为 segment_A**（`btc_model/`），备选方案 Row P（`gemini_idea/`）保留作对照。
2. **[Hardhat 智能合约框架](#hardhat-智能合约框架)**——以太坊示例合约、单元测试与部署脚本。

---

# BTC 15 分钟收益预测模型

## 任务

- 数据：BTC 15 分钟 K 线（OHLCV）。训练集 `train.csv.zip`（2012-01-01 → 2026-10-16 03:00），测试集 `test.csv`（2026-10-16 03:15 → 2026-11-15 03:15，2,881 根）。
- 目标：`Target(T) = log(Close[T+1] / Close[T])`，即下一根 K 线的对数收益。
- 评分：预测与目标的 Pearson 相关系数。

## 交付物与复现

| 文件 | 内容 |
|---|---|
| [`notebook.ipynb`](notebook.ipynb) | **端到端复现**：从 `train.csv.zip` / `test.csv` 开始，因子 → 防泄露审计 → 训练 → 后处理 → 提交（已运行，含输出） |
| `submission.csv` | 最终提交（2,881 行，`Timestamp,Prediction`，无 NaN / Inf） |
| `model.pkl` | 测试折的全部模型（3 模型 × 3 种子）、HMM 参数、标准化常数、σ 缩放与周末权重 |
| [`results/final_cv_comparison.md`](results/final_cv_comparison.md) | 方案选择依据：segment_A vs Row P vs 50/50 融合（同一套 CV 切分） |
| [`results/segment_A_final_cv.md`](results/segment_A_final_cv.md) | segment_A 在 24 × 30 天验证折上的结果与防泄露审计 |

```bash
# 1. 安装依赖（已在 Python 3.13 上测试）
pip install -r requirements.txt          # 运行 notebook 另需：pip install notebook

# 2a. 用 Jupyter 打开并运行 notebook.ipynb（4 核约 1 小时）
# 2b. 或用命令行一次跑完，生成 submission.csv 与 model.pkl
python -m btc_model.final_pipeline
```

流水线只使用训练期标签；`test.csv` 只用于构造测试期的因子（OHLCV），不用于计算任何测试期收益或分数。中间结果写入 `outputs/`（已被 `.gitignore` 忽略）。

## 最终方案：segment_A

```
OHLCV（train + test 按时间拼接）──► 156 个因果因子 + σ ──► 3 个梯度提升模型（每个 3 个种子）──► z 空间预测
      ──► 因果标准化（除以上一个窗口的标准差）、等权融合 ──► × min(Parkinson σ, 2×30 天中位数)³ ──► × 周末权重 ──► 提交
```

### 因子（156 个，全部只使用当前及之前的 K 线）

| 类别 | 数量 | 内容 |
|---|---|---|
| 基础因子 | 87 | 多期收益与滞后收益、已实现/Parkinson 波动率、K 线形态（收盘位置、影线、实体）、成交量与 Amihud 流动性、均线偏离、EMA/MACD、RSI、布林带、高低点距离、自相关/偏度/峰度、时间编码 |
| 多周期 MTF | 27 | 1h / 4h / 1d 已完成 K 线的收益、波动率、RSI、振幅、成交量 |
| HMM 状态 | 4 | 3 状态高斯 HMM 的因果前向滤波概率（只用 2018-01 → 2024-01 数据拟合，早于所有验证期） |
| 指数平滑 ES | 24 | 8 个噪声较大的单根因子做 EWM 平滑（半衰期 1 小时 / 4 小时 / 1 天） |
| 波动率归一 VN | 14 | 多周期收益、均线偏离、EMA 交叉除以 σ·√w |

每个因子的定义、使用模型与重要性见 [`docs/segment_A_模型与因子说明.md`](docs/segment_A_模型与因子说明.md)。

### 模型

| 模型 | 算法 | 因子 | 训练目标 | 主要参数 |
|---|---|---|---|---|
| `lgb_esvn` | LightGBM | 基础 + ES + VN（125） | 波动率归一 `Target/σ` | Huber，lr 0.03，200 轮，31 叶，min_data_in_leaf 500 |
| `cat_full` | CatBoost | 基础 + MTF + HMM（118） | 原始 `Target` | Huber，lr 0.05，400 轮，深度 6 |
| `cat_esvn` | CatBoost | 全部（156） | 波动率归一 `Target/σ` | 同 `cat_full` |

- 每个模型 3 个随机种子（0、1、2）取平均；样本权重按时间衰减（半衰期 365 天）；训练目标先除以自身标准差，Huber δ = 1 个标准差。
- σ：15 分钟收益平方的 EWM（半衰期 1 天）开方。

### 后处理（全部因果）

1. **z 空间**：所有模型预测统一换算为"预测收益 ÷ σ"。
2. **因果标准化 + 等权融合**：每个模型在第 k 个窗口的预测除以它在**上一个窗口**的预测标准差，等权平均后再做一次同样的标准化（只用过去的预测，不用标签）。
3. **σ 缩放**：乘 `σ_eff³`，`σ_eff = min(Parkinson σ, 2 × 过去 30 天 σ 中位数)`。高波动时段可预测性更高，Pearson 会奖励把预测幅度放在这些时段；截顶防止极端时段独占权重。
4. **周末权重**：walk-forward 估计（第 k 折只用更早折的样本外表现，λ = 1，截断到 [0.5, 2]），测试期用全部 24 折。

后处理配置在原始开发中按验证折选定后锁定（`results/postproc_selected.json`、`results/segment_selected.json`）。

### 验证方式

- **新鲜度对齐的滚动验证**：测试期前 720 天切成 24 个 30 天折，每折模型只用该折开始前 1 小时之前的数据训练（与"训练到测试开始、预测 30 天"一致）。
- **选择与确认分离**：所有设计都只在第 0–17 折（周末权重用第 6–17 折）上按"各折 Pearson 均值 − 标准差"选择；第 18–23 折只用于确认。

### 防泄露审计（`notebook.ipynb` 第 2 节）

- **未来篡改测试**：在 5 个时点（train 最后一根、test 第一根、test 中段、test 后半起点、倒数第 50 根）把之后的 OHLCV 改成 NaN / 随机噪声 / 直接截断，重新计算全部 156 个因子，之前每一行每一列都逐位不变——15 项全部 `mismatched_cols == 0`。
- **源码扫描**：无 `shift(-k)`、`diff(-k)`、`center=True`、`bfill` 等。扫描仍报告的 `.fit()` 是 HMM 在 2024-01 前训练数据上的拟合（参数随后固定），`fillna(0.0)` 是 HMM 观测预热期的常数填充。
- **确定性**：同一份数据、同一种子训练两次，预测最大绝对差 < 1e-12（LightGBM 多线程浮点求和顺序造成的误差）。
- 与原开发版本相比，为满足因果要求做了两处修改：σ 预热期的 `bfill()` 改为固定下限（2018 年起的数值不变）；窗口标准化由"窗口自身标准差"改为"上一个窗口的标准差"。

## 结果

### 方案选择：同一套 5 折 purged + embargoed 切分（只用训练期标签）

验证块 2025-07-23 → 2026-10-16，每折 90 天，purge 1 + embargo 96 根（[`results/final_cv_comparison.md`](results/final_cv_comparison.md)）：

| 方案 | F0 | F1 | F2 | F3 | F4 | 均值 | 标准差 | 均值−标准差 | 拼接 ρ |
|---|---|---|---|---|---|---|---|---|---|
| **segment_A（最终）** | +0.0783 | +0.0334 | +0.0631 | +0.0243 | +0.0431 | **+0.0484** | 0.0197 | **+0.0287** | **+0.0471** |
| 50/50 标准化融合 | +0.0703 | +0.0328 | +0.0584 | +0.0255 | +0.0325 | +0.0439 | 0.0173 | +0.0266 | +0.0437 |
| Row P（`gemini_idea/`） | +0.0476 | +0.0241 | +0.0435 | +0.0213 | +0.0203 | +0.0313 | 0.0117 | +0.0196 | +0.0334 |

segment_A 在两项选择指标（均值−标准差、拼接 ρ）上都最高，在 F3、F4（2026-04 → 2026-10，不在 segment_A 原设计的选择期内）上也优于 Row P。两个方案的设计都曾在与这些验证块部分重叠的时期上做过选择，分数带有一定的选择偏差。

### segment_A 的 24 × 30 天验证（[`results/segment_A_final_cv.md`](results/segment_A_final_cv.md)）

| 阶段 | 第 6–17 折均值 | 标准差 | 均值−标准差 | 第 18–23 折均值 | 全 24 折均值 | 正折 |
|---|---|---|---|---|---|---|
| z 空间（等权融合） | +0.0449 | 0.0195 | +0.0254 | +0.0172 | +0.0365 | 24/24 |
| × σ_eff³ | +0.0576 | 0.0183 | +0.0393 | +0.0262 | +0.0509 | 23/24 |
| **最终（+ 周末权重）** | **+0.0587** | 0.0174 | **+0.0414** | **+0.0286** | +0.0521 | 23/24 |

测试折使用的周末权重：周末 ×1.78、工作日 ×0.89。第 18–23 折（最近 6 个月）的 Pearson 约为之前的一半，说明市场状态在变化。

### 最终模型选择：为什么是 A3（只用训练期 24 × 30 天 CV）

所有候选都在同一套 24 个 30 天验证折上评估（每折只用该折开始前的数据训练）。事先约定的采用规则：候选必须在**选择集（第 6–17 折）均值−标准差**和**确认集（第 18–23 折）均值**两项上**都**优于 A3，才会替换 A3。

| 候选 | 第 6–17 折均值 | 标准差 | 均值−标准差 | 第 18–23 折均值 | 全 24 折均值 | 正折 | 两项都优于 A3？ |
|---|---|---|---|---|---|---|---|
| **A3（最终模型）** | +0.0587 | 0.0174 | **+0.0414** | +0.0286 | **+0.0521** | 23/24 | — |
| 方向对称增强，σ³ | +0.0592 | 0.0204 | +0.0388 | +0.0290 | +0.0485 | 22/24 | 否 |
| 输出层加权 A3 + v6（walk-forward） | +0.0577 | 0.0193 | +0.0384 | +0.0286 | +0.0516 | 23/24 | 否 |
| 四成员等权 A3 + v6 | +0.0544 | 0.0190 | +0.0354 | +0.0246 | +0.0490 | 23/24 | 否 |
| 方向对称 + σ¹ | +0.0551 | 0.0204 | +0.0347 | +0.0268 | +0.0443 | 24/24 | 否 |
| σ¹（降低 σ 幂次） | +0.0524 | 0.0183 | +0.0341 | +0.0248 | +0.0449 | 24/24 | 否 |
| 近期 2 年窗口模型（`results/planb.md`，原开发版本\*） | +0.0555 | 0.0183 | +0.0372 | +0.0196 | — | — | 否 |

\* 该实验在因果标准化修改之前完成，当时 A3 为 +0.0410 / +0.0289（同口径比较仍是 A3 两项都更高）。

- A3 的选择集均值−标准差在所有候选中**最高**，全 24 折均值也最高。
- 确认集上各候选与 A3 很接近：方向对称（σ³）高 0.0004、输出层加权持平，其余都更低。**没有任何候选在两项上同时优于 A3**，因此 A3 定为最终模型。
- 与备选方案 Row P、50/50 融合在 5 × 90 天切分上的比较见上表（A3 在均值−标准差与拼接 ρ 上都最高）。
- 各实验的完整记录：[`results/symmetry_cv.md`](results/symmetry_cv.md)、[`results/v6_blend_cv.md`](results/v6_blend_cv.md)、[`results/planb.md`](results/planb.md)。

## 备选方案：Row P（`gemini_idea/`）

5 个模型（LightGBM / CatBoost / CNN-GRU 用 72 个特征，Ridge 77 个，regime_ridge 12 个）的 walk-forward SLSQP 风险调整融合。完整说明、6 轮消融记录与端到端复现见 [`gemini_idea/README.md`](gemini_idea/README.md) 与 [`notebooks/row_p_pipeline.ipynb`](notebooks/row_p_pipeline.ipynb)。重新生成对比表：

```bash
python -m gemini_idea.run_features && python -m gemini_idea.train && python -m gemini_idea.ensemble   # Row P（约 30 分钟）
python -m gemini_idea.compare_segment_a audit && python -m gemini_idea.compare_segment_a train && python -m gemini_idea.compare_segment_a eval
```

## 目录结构（模型部分）

```
.
├── notebook.ipynb           # 最终方案 segment_A 端到端流程（已运行，含输出）
├── submission.csv / model.pkl
├── btc_model/               # segment_A
│   ├── final_pipeline.py    # 端到端流水线（notebook 逐步调用）
│   ├── build_final_notebook.py  # 生成 / 执行 notebook.ipynb
│   ├── features.py          # 基础 87 + 多周期 27 + HMM 4 个因子
│   ├── es_vn.py             # 指数平滑 24 + 波动率归一 14 个因子，σ
│   ├── fresh_cv.py          # 24×30 天新鲜度对齐验证，训练各折模型
│   ├── postproc.py          # σ 表、因果标准化；后处理网格（开发期选择配置用）
│   ├── segment_weight.py    # 分组可靠性加权网格（开发期选择周末维度用）
│   ├── check_leakage.py     # 截断泄漏检查
│   ├── fresh_blend.py / planb.py / dropfeat.py / final_variant.py   # 开发期实验
│   ├── importance.py / perm_importance.py / perm_report.py          # 因子重要性
│   └── factor_doc.py        # 生成 docs/segment_A_模型与因子说明.md
├── gemini_idea/             # 备选方案 Row P 与同切分对比脚本（compare_segment_a.py）
├── notebooks/row_p_pipeline.ipynb       # Row P 端到端流程（已运行，含输出）
├── docs/segment_A_模型与因子说明.md      # 模型、流水线与全部因子说明
├── results/                 # 各实验的表格、图与选中配置
├── submissions/             # 开发期各版本提交文件（gemini/ 为 Row P）
├── train.csv.zip / test.csv / sample_submission.csv
└── requirements.txt
```

## 主要结果文件

| 文件 | 内容 |
|---|---|
| [`results/final_cv_comparison.md`](results/final_cv_comparison.md) | segment_A vs Row P vs 50/50 融合（同一套 5 折切分）+ segment_A 防泄露审计 |
| [`results/segment_A_final_cv.md`](results/segment_A_final_cv.md) | segment_A 最终流水线在 24 个验证折上的结果 |
| [`results/fresh_cv.md`](results/fresh_cv.md) | 单模型 × σ 幂次、模型年龄效应、融合候选 |
| [`results/postproc.md`](results/postproc.md) | 后处理网格与单因素效应 |
| [`results/segment_weight.md`](results/segment_weight.md) | 分组加权（walk-forward）结果 |
| [`results/feature_importance.png`](results/feature_importance.png) | 156 个因子的训练增益重要性 |
| [`results/perm_importance.md`](results/perm_importance.md) | 置换重要性（单因子与因子组） |
| [`results/planb.md`](results/planb.md) / [`results/dropfeat.md`](results/dropfeat.md) | 未采用实验的结果 |
| [`results/gemini/ablation.md`](results/gemini/ablation.md) | Row P 的 6 轮消融记录 |
| [`results/symmetry_cv.md`](results/symmetry_cv.md) | 方向对称增强 × σ 幂次实验（未采用：均未同时提升选择集 mean−std 与确认集均值） |
| [`results/v6_blend_cv.md`](results/v6_blend_cv.md) | segment_A + 外部 v6 模型融合实验（未采用：四成员等权与 walk-forward 输出层加权均未通过采用规则） |

---

# Hardhat 智能合约框架

基于 [Hardhat](https://hardhat.org/) 的以太坊智能合约开发项目框架，包含示例合约、单元测试与部署脚本。

## 技术栈

- **Solidity** 0.8.24（启用优化器）
- **Hardhat** 2.x + `@nomicfoundation/hardhat-toolbox`（ethers v6、Chai matchers、Gas Reporter、Coverage、Etherscan 验证）
- **Node.js** 18+（推荐 20 / 22）

## 目录结构

```
.
├── contracts/          # Solidity 合约
│   └── Lock.sol        # 示例：时间锁合约
├── scripts/
│   └── deploy.js       # 部署脚本
├── test/
│   └── Lock.test.js    # 单元测试
├── hardhat.config.js   # Hardhat 配置（编译器、网络、Etherscan）
├── .env.example        # 环境变量模板
└── package.json
```

## 快速开始

```bash
# 1. 安装依赖
npm install

# 2. 编译合约
npm run compile

# 3. 运行测试
npm test

# 4. 测试覆盖率
npm run coverage
```

## 本地部署

在一个终端启动本地节点：

```bash
npm run node
```

在另一个终端部署：

```bash
npm run deploy:local
```

## 部署到 Sepolia 测试网

1. 复制环境变量模板并填写：

   ```bash
   cp .env.example .env
   ```

   | 变量 | 说明 |
   | --- | --- |
   | `SEPOLIA_RPC_URL` | Sepolia RPC 地址（Infura / Alchemy 等） |
   | `PRIVATE_KEY` | **测试钱包**私钥（切勿使用存有真实资产的钱包） |
   | `ETHERSCAN_API_KEY` | 用于合约源码验证 |

2. 部署：

   ```bash
   npm run deploy:sepolia
   ```

3. （可选）在 Etherscan 上验证合约：

   ```bash
   npx hardhat verify --network sepolia <合约地址> <构造参数>
   ```

> ⚠️ `.env` 已被 `.gitignore` 忽略，请勿将私钥提交到仓库。

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `npm run compile` | 编译合约 |
| `npm test` | 运行测试 |
| `npm run coverage` | 生成测试覆盖率报告 |
| `npm run node` | 启动本地 Hardhat 节点 |
| `npm run deploy:local` | 部署到本地节点 |
| `npm run deploy:sepolia` | 部署到 Sepolia |
| `npm run clean` | 清理编译产物和缓存 |

## 示例合约：Lock

`Lock.sol` 在部署时锁定一笔 ETH，到达 `unlockTime` 后只有部署者（owner）可以提取。可在此基础上替换为你自己的合约。

## License

MIT
