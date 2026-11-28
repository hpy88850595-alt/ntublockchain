"""
数据加载、拼接与切分 (Load → concat → split)
============================================

红线 2：为了让 test 开头的若干行也拥有完整的回看窗口，先把 train 与 test
按时间升序拼接成一张连续表，在这张表上只做向后看的 rolling / ewm / shift(+k)，
最后在 test 的第一个时间戳处精确切回两部分。

时间约定
--------
- 每行时间戳 ``T`` 是 15 分钟 K 线的开盘时间；该行的 OHLCV 在 ``T+15min``
  时已全部已知。
- ``Target(T) = ln(Close[T+1] / Close[T])``。test 的 Target 未知，记为 NaN。
- 因此 ``T`` 行的特征可以使用 ``T`` 行本身（含 Close[T]）及之前的所有行。
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from gemini_idea.config import DATA_DIR, TEST_CSV, TRAIN_CSV, TRAIN_ZIP, TEST_ROWS

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _ensure_train_csv() -> None:
    if not TRAIN_CSV.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(TRAIN_ZIP) as z:
            z.extract("train.csv", DATA_DIR)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取原始 train / test（不做任何变换）。"""
    _ensure_train_csv()
    train = pd.read_csv(TRAIN_CSV, parse_dates=["Timestamp"])
    test = pd.read_csv(TEST_CSV, parse_dates=["Timestamp"])
    return train, test


def concat_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """按时间严格升序拼接 train 与 test，返回 (拼接表, test 起始时间戳)。

    拼接表新增 ``is_test`` 列；test 的 Target 为 NaN。
    """
    tr = train.copy()
    te = test.copy()
    te["Target"] = np.nan
    tr["is_test"] = False
    te["is_test"] = True
    test_start = te["Timestamp"].min()

    # 时间不可重叠：train 必须全部早于 test
    assert tr["Timestamp"].max() < test_start, "train 与 test 时间重叠"

    df = pd.concat([tr, te], ignore_index=True).sort_values("Timestamp", kind="stable")
    df = df.reset_index(drop=True)

    # 严格递增 + 等间隔 15 分钟（行偏移 shift(k) 才等价于时间偏移 k×15min）
    dt = df["Timestamp"].diff().dropna()
    assert (dt > pd.Timedelta(0)).all(), "时间戳不是严格递增"
    n_gap = int((dt != pd.Timedelta("15min")).sum())
    assert n_gap == 0, f"存在 {n_gap} 处非 15 分钟间隔，行偏移不再等于时间偏移"
    return df, test_start


def split_at(df: pd.DataFrame, test_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在 test 起始时间戳处精确切回 train_df / test_df。"""
    train_df = df[df["Timestamp"] < test_start].reset_index(drop=True)
    test_df = df[df["Timestamp"] >= test_start].reset_index(drop=True)
    assert len(test_df) == TEST_ROWS, f"test 行数 {len(test_df)} != {TEST_ROWS}"
    assert test_df["Target"].isna().all() and train_df["Target"].notna().all()
    return train_df, test_df
