"""
全局配置与可复现性 (config.py)
================================
所有脚本的第一个 import 都应是本模块：import 时即固定 random / numpy / PYTHONHASHSEED。

注意 PYTHONHASHSEED：解释器启动之后再写 os.environ 不会改变当前进程的 hash 随机化，
它只对之后派生的子进程（multiprocessing / subprocess / joblib loky）生效。
若需要当前进程的 str-hash 也可复现，请以 `PYTHONHASHSEED=42 python ...` 启动。
本管线不依赖 set/dict-of-str 的迭代顺序，因此两种方式结果一致。
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED: int = 42


def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


set_global_seed()

# ---------------------------------------------------------------------------
# 数据与时间常量
# ---------------------------------------------------------------------------
PKG_DIR = Path(__file__).resolve().parent
REPORT_DIR = PKG_DIR / "reports"
# 数据搜索顺序：环境变量 CRYPTO_DATA_DIR → step1/data → 仓库根目录
DATA_DIR_CANDIDATES = [
    Path(os.environ["CRYPTO_DATA_DIR"]) if os.environ.get("CRYPTO_DATA_DIR") else None,
    PKG_DIR / "data",
    PKG_DIR.parents[1],
]

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
TARGET_COL = "Target"
TS_COL = "Timestamp"

BAR_MINUTES = 15
BARS_PER_DAY = 24 * 60 // BAR_MINUTES           # 96
TEST_ROWS = 2881

N_SPLITS = 5
VAL_SIZE = 90 * BARS_PER_DAY                    # 8,640 行 = 90 天
PURGE = 1                                       # Target_t 用到 Close_{t+1}
EMBARGO = BARS_PER_DAY                          # 96 行 = 24 小时
