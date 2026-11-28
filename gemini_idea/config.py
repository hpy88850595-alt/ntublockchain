"""
全局配置与可复现性 (Global config & reproducibility)
====================================================

红线 3：所有随机种子在这里统一固定，所有脚本的第一行 import 必须是本模块，
并在任何建模代码之前调用 ``set_global_seed()``。

覆盖范围:
  - Python ``random``、``PYTHONHASHSEED``
  - ``numpy``
  - ``torch``（CPU / CUDA，含 cuDNN 确定性开关）
  - LightGBM / CatBoost / XGBoost：这三个库没有全局种子，
    必须在构造模型时传入参数，因此这里提供 ``LGB_SEED_PARAMS`` 等字典，
    Module 3 构建模型时统一 ``**`` 展开，避免遗漏。
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED: int = 42

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"                       # 解压后的 train.csv（gitignore）
TRAIN_ZIP = ROOT / "train.csv.zip"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = ROOT / "test.csv"
SAMPLE_SUB = ROOT / "sample_submission.csv"
OUT_DIR = ROOT / "outputs" / "gemini"          # 特征缓存 / OOF / 模型（gitignore）
REPORT_DIR = ROOT / "results" / "gemini"       # 可入库的 Markdown / 图表

# ---------------------------------------------------------------------------
# 时间常量（以 15 分钟 K 线为单位）
# ---------------------------------------------------------------------------
BARS_PER_HOUR = 4
BARS_PER_DAY = 96
EMBARGO_BARS = 96            # 隔离期 = 24 小时
TEST_ROWS = 2881             # test.csv 行数（提交校验用）

# ---------------------------------------------------------------------------
# 各 GBDT 库的种子参数（构造模型时展开）
# ---------------------------------------------------------------------------
LGB_SEED_PARAMS = dict(
    seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED,
    data_random_seed=SEED, deterministic=True, force_row_wise=True,
)
CAT_SEED_PARAMS = dict(random_seed=SEED)
XGB_SEED_PARAMS = dict(random_state=SEED, seed=SEED)


def set_global_seed(seed: int = SEED) -> None:
    """固定 random / numpy / torch 的全局随机状态。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch 仅 Module 3 需要；未安装时不影响特征工程
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


set_global_seed()
