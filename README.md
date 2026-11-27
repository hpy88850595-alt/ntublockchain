# ntublockchain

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
