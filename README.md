# ntublockchain

本仓库包含两部分：

1. **[BTC 15 分钟收益预测模型](#btc-15-分钟收益预测模型)**（`btc_model/`）——Kaggle 课程竞赛 *SC6117 Assignment: Crypto Forecasting* 的建模代码、结果与提交文件，最终方案为 **segment_A**。
2. **[Hardhat 智能合约框架](#hardhat-智能合约框架)**——以太坊示例合约、单元测试与部署脚本。

> **`gemini-idea` 分支**：另一套独立方案 `gemini_idea/`（最终方案 Row P，5 模型 walk-forward 融合）。
> 从零端到端复现：运行仓库根目录的 **`notebook.ipynb`**，生成 `submissions/gemini/submission.csv`；
> 说明见 [`gemini_idea/README.md`](gemini_idea/README.md)。

---

# BTC 15 分钟收益预测模型

## 任务

- 数据：BTC 15 分钟 K 线（OHLCV）。训练集 `train.csv.zip`（2012-01-01 → 2026-10-16 03:00），测试集 `test.csv`（2026-10-16 03:15 → 2026-11-15 03:15，2881 根）。
- 目标：`Target(T) = log(Close[T+1] / Close[T])`，即下一根 K 线的对数收益。
- 评分：预测与目标的 Pearson 相关系数；公榜 = 测试期前半，私榜 = 后半。

## 最终模型：segment_A

```
OHLCV ──► 156 个因果因子 ──► 3 个梯度提升模型（每个 3 个种子）──► z 空间预测
      ──► 折内标准化、等权融合 ──► × min(Parkinson σ, 2×30 天中位数)³ ──► × 周末权重 ──► 提交
```

### 因子（156 个，全部只使用当前及之前的 K 线）

| 类别 | 数量 | 内容 |
|---|---|---|
| 基础因子 | 87 | 多期收益与滞后收益、已实现/Parkinson 波动率、K 线形态（收盘位置、影线、实体）、成交量与 Amihud 流动性、均线偏离、EMA/MACD、RSI、布林带、高低点距离、自相关/偏度/峰度、时间编码 |
| 多周期 MTF | 27 | 1h / 4h / 1d 已完成 K 线的收益、波动率、RSI、振幅、成交量，及当前未完成大周期的部分收益 |
| HMM 状态 | 4 | 3 状态高斯 HMM 的因果前向滤波概率（只用 2024 年以前数据拟合） |
| 指数平滑 ES | 24 | 8 个噪声较大的单根因子做 EWM 平滑（半衰期 1 小时 / 4 小时 / 1 天） |
| 波动率归一 VN | 14 | 多周期收益、均线偏离、EMA 交叉除以 σ·√w |

每个因子的定义、使用模型与重要性见 [`docs/segment_A_模型与因子说明.md`](docs/segment_A_模型与因子说明.md)。

### 模型

| 模型 | 算法 | 因子 | 训练目标 | 主要参数 |
|---|---|---|---|---|
| `lgb_esvn` | LightGBM | 基础 + ES + VN（125） | 波动率归一 `Target/σ` | Huber，lr 0.03，200 轮，31 叶，min_data_in_leaf 500 |
| `cat_full` | CatBoost | 基础 + MTF + HMM（118） | 原始 `Target` | Huber，lr 0.05，400 轮，深度 6 |
| `cat_esvn` | CatBoost | 全部（156） | 波动率归一 `Target/σ` | 同 `cat_full` |

- 每个模型 3 个随机种子取平均；样本权重按时间衰减（半衰期 365 天）；训练目标先除以自身标准差，Huber δ = 1 个标准差。
- σ：15 分钟收益平方的 EWM（半衰期 1 天）开方。

### 后处理

1. **z 空间**：所有模型预测统一换算为"预测收益 ÷ σ"。
2. **折内标准化 + 等权融合**：每个模型的预测在每个 30 天窗口内除以自身标准差后平均（只用预测，不用标签）。
3. **σ 缩放**：乘 `σ_eff³`，`σ_eff = min(Parkinson σ, 2 × 过去 30 天 σ 中位数)`。高波动时段可预测性更高，Pearson 会奖励把预测幅度放在这些时段；截顶防止极端时段独占权重。
4. **周末权重**：walk-forward 估计（第 k 折只用更早折的样本外表现），测试期周末 ×1.77、工作日 ×0.89。

### 验证方式

- **新鲜度对齐的滚动验证**：测试期前 720 天切成 24 个 30 天折，每折模型只用该折开始前的数据训练（与"训练到测试开始、预测 30 天"一致）。
- **选择与确认分离**：所有设计都只在第 0–17 折（周末权重用第 6–17 折）上按"各折 Pearson 均值 − 标准差"选择；第 18–23 折（最近 6 个月）只用于确认。
- 测试期分数只做事后评估，从不参与选择。
- 截断泄漏检查（`btc_model/check_leakage.py`）：PASS。

### 结果

| 指标 | segment_A |
|---|---|
| 验证第 6–17 折 Pearson 均值 / mean−std | +0.0585 / +0.0410（12/12 折为正） |
| 验证第 18–23 折 Pearson 均值 | +0.0289 |
| 测试期公榜（前半，事后） | +0.0065 |
| 测试期私榜（后半，事后） | +0.0871 |

主要改进路径（测试期分数均为事后计算）：

| 版本 | 改动 | 公榜 | 私榜 |
|---|---|---|---|
| `blend` | 原始 LightGBM + CatBoost 融合，90 天折 | −0.0287 | +0.0269 |
| `fresh_selected` | ES/VN 因子、新鲜度对齐验证、σ² 缩放 | +0.0057 | +0.0493 |
| `postproc_selected` | Parkinson σ、截顶 2×、σ³、CatBoost 3 种子 | +0.0118 | +0.0717 |
| **`segment_A`** | **+ 周末权重（walk-forward）** | **+0.0065** | **+0.0871** |

> ⚠️ 私榜分数高度集中：测试期最后约 3 小时（11-15 周日 00:00–03:15）的极端波动贡献了约 +0.068，去掉这一天后私榜约 +0.028。详见 [`results/test_analysis.md`](results/test_analysis.md)。

试过但未采用：预测指数平滑、预测截尾、按时段/趋势/成交量分组加权、近期窗口（1 年/2 年）模型、删除低贡献因子。原因见说明文档第 7 节。

## 快速开始

```bash
# 1. 安装依赖（已在 Python 3.13 上测试）
pip install -r requirements.txt

# 2. 解压训练数据
mkdir -p data && unzip -o train.csv.zip train.csv -d data

# 3a. 一步看完整流程（读取缓存；无缓存时会自动训练）——用 Jupyter / VS Code 打开：
#     notebooks/segment_A_workflow.ipynb   （Jupyter 需另行安装：pip install notebook）

# 3b. 或用脚本从头复现（4 核约 1 小时）
python btc_model/fresh_cv.py                                   # 24 折 + 测试折，5 个候选模型
python btc_model/fresh_cv.py --models cat_full,cat_esvn \
       --seed-offset 1 --seeds 2 --tag s12                     # CatBoost 额外 2 个种子
python btc_model/postproc.py                                   # 后处理网格（σ、截顶、幂次）
python btc_model/segment_weight.py                             # 周末权重 → submissions/submission_segment_A.csv

# 4. （可选）事后评分与归因
python btc_model/score_test.py && python btc_model/analyze_test.py
```

中间结果写入 `outputs/`（已被 `.gitignore` 忽略）。

## 目录结构（模型部分）

```
.
├── btc_model/
│   ├── features.py          # 基础 87 + 多周期 27 + HMM 4 个因子
│   ├── es_vn.py             # 指数平滑 24 + 波动率归一 14 个因子，σ
│   ├── check_leakage.py     # 截断泄漏检查
│   ├── fresh_cv.py          # 24×30 天新鲜度对齐验证，训练各折模型
│   ├── fresh_blend.py       # 模型组合与 σ 幂次选择
│   ├── postproc.py          # 后处理网格（平滑、σ 估计、截顶、截尾、幂次）
│   ├── segment_weight.py    # 分组可靠性加权（最终选中周末维度）→ segment_A
│   ├── planb.py             # 近期窗口模型实验（未采用）
│   ├── dropfeat.py          # 删因子实验（未采用）
│   ├── final_variant.py     # 任意变体走最终流水线生成提交
│   ├── importance.py        # 训练增益重要性
│   ├── perm_importance.py   # 置换重要性（24 折）；perm_report.py 出表和图
│   ├── score_test.py        # 测试期公榜/私榜事后评分
│   ├── analyze_test.py      # 分数归因（极端 K 线、周末、按天）
│   ├── evaluate_all.sh      # 一键：融合 → 后处理 → 加权 → 评分 → 归因
│   ├── build_notebook.py    # 生成 notebooks/segment_A_workflow.ipynb
│   └── factor_doc.py        # 生成 docs/segment_A_模型与因子说明.md
├── notebooks/segment_A_workflow.ipynb   # segment_A 完整流程（已运行，含输出）
├── docs/segment_A_模型与因子说明.md      # 模型、流水线与全部因子说明
├── results/                 # 各实验的表格、图与选中配置（*.md / *.csv / *.png / *.json）
├── submissions/             # 提交文件；最终提交 submission_segment_A.csv
├── train.csv.zip / test.csv / sample_submission.csv
└── requirements.txt
```

## 主要结果文件

| 文件 | 内容 |
|---|---|
| [`results/fresh_cv.md`](results/fresh_cv.md) | 单模型 × σ 幂次、模型年龄效应、融合候选 |
| [`results/postproc.md`](results/postproc.md) | 后处理网格与单因素效应 |
| [`results/segment_weight.md`](results/segment_weight.md) | 分组加权（walk-forward）结果 |
| [`results/test_analysis.md`](results/test_analysis.md) | 全部提交的公榜/私榜排名与分数归因 |
| [`results/feature_importance.png`](results/feature_importance.png) | 156 个因子的训练增益重要性 |
| [`results/perm_importance.md`](results/perm_importance.md) | 置换重要性（单因子与因子组） |
| [`results/planb.md`](results/planb.md) / [`results/dropfeat.md`](results/dropfeat.md) | 未采用实验的结果 |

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
