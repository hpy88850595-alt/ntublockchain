"""
安全数据加载与拼接 (data.py)
============================
- load_train / load_test：按时间戳升序排列，并断言 15 分钟等距、无重复、无缺失、价格为正。
- concat_train_test：只拼接 OHLCV（绝不带入 Target），返回 (full_ohlcv, test_start_idx)。
  full_ohlcv.iloc[:test_start_idx] 是训练期，full_ohlcv.iloc[test_start_idx:] 是测试期。
- verify_target：只用训练期 Close 重算 ln(C_{t+1}/C_t) 核对给定 Target（不读取 test 的 Close）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C


def _find(name: str) -> Path:
    for d in C.DATA_DIR_CANDIDATES:
        if d is None:
            continue
        for fn in (name, name + ".zip"):
            if (Path(d) / fn).is_file():
                return Path(d) / fn
    raise FileNotFoundError(f"找不到 {name}(.zip)；请设置环境变量 CRYPTO_DATA_DIR 指向数据目录")


def assert_regular_grid(ts: pd.Series, name: str) -> None:
    """严格递增 + 无重复 + 每步恰为 15 分钟。"""
    assert not ts.isna().any(), f"{name}: 时间戳含缺失"
    assert not ts.duplicated().any(), f"{name}: 存在重复时间戳"
    step = ts.diff().dropna()
    bad = step != pd.Timedelta(minutes=C.BAR_MINUTES)
    assert not bad.any(), f"{name}: {int(bad.sum())} 处时间间隔不是 {C.BAR_MINUTES} 分钟，首例 {ts[bad.index[0]]}"


def _load(path: Path, name: str, with_target: bool) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[C.TS_COL])
    cols = [C.TS_COL] + C.OHLCV + ([C.TARGET_COL] if with_target else [])
    missing = set(cols) - set(df.columns)
    assert not missing, f"{name}: 缺少列 {missing}"
    df = df[cols].sort_values(C.TS_COL, kind="stable").reset_index(drop=True)
    assert_regular_grid(df[C.TS_COL], name)
    ohlcv = df[C.OHLCV].to_numpy(float)
    assert np.isfinite(ohlcv).all(), f"{name}: OHLCV 含 NaN/inf"
    assert (df[["Open", "High", "Low", "Close"]].to_numpy() > 0).all(), f"{name}: 价格含非正值"
    return df


def load_train(path: str | Path | None = None) -> pd.DataFrame:
    return _load(Path(path) if path else _find("train.csv"), "train", with_target=True)


def load_test(path: str | Path | None = None, expected_rows: int | None = C.TEST_ROWS) -> pd.DataFrame:
    df = _load(Path(path) if path else _find("test.csv"), "test", with_target=False)
    if expected_rows is not None:
        assert len(df) == expected_rows, f"test 行数 {len(df)} != {expected_rows}"
    return df


def concat_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """仅拼接 OHLCV 用于因果特征计算。返回 (full, test_start_idx)。

    full 以 Timestamp 为 DatetimeIndex，行位置与 train/test 拼接顺序一致。
    """
    assert C.TARGET_COL not in test_df.columns, "test 不应含 Target"
    gap = test_df[C.TS_COL].iloc[0] - train_df[C.TS_COL].iloc[-1]
    assert gap == pd.Timedelta(minutes=C.BAR_MINUTES), f"train 末尾与 test 起点不连续，间隔 {gap}"
    full = pd.concat([train_df[[C.TS_COL] + C.OHLCV], test_df[[C.TS_COL] + C.OHLCV]], ignore_index=True)
    assert_regular_grid(full[C.TS_COL], "train+test")
    test_start_idx = len(train_df)
    assert full[C.TS_COL].iloc[test_start_idx] == test_df[C.TS_COL].iloc[0]
    full = full.set_index(C.TS_COL)
    full.attrs["test_start_idx"] = test_start_idx
    return full, test_start_idx


def split_at_test_start(obj, test_start_idx: int):
    """在 test_start_idx 处无损切分（DataFrame / Series / ndarray）。"""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.iloc[:test_start_idx], obj.iloc[test_start_idx:]
    return obj[:test_start_idx], obj[test_start_idx:]


def verify_target(full: pd.DataFrame, train_df: pd.DataFrame, tol: float = 1e-9) -> float:
    """用训练期自身的 Close 重算 Target，返回最大绝对误差。

    只比较前 n-1 行：最后一行的 Target 依赖 test 首根 Close，按规定不读取 test 的 Close 做收益计算，
    该行直接采用 train.csv 给定的标签。
    """
    n = len(train_df)
    c = full["Close"].to_numpy()[:n]
    recomputed = np.log(c[1:] / c[:-1])
    err = float(np.max(np.abs(recomputed - train_df[C.TARGET_COL].to_numpy()[:-1])))
    assert err < tol, f"Target 与 ln(C[t+1]/C[t]) 不一致，max_err={err:.3e}"
    return err


if __name__ == "__main__":
    tr, te = load_train(), load_test()
    full, i0 = concat_train_test(tr, te)
    print(f"train={len(tr):,} test={len(te):,} full={len(full):,} test_start_idx={i0:,}")
    print(f"train: {tr[C.TS_COL].iloc[0]} → {tr[C.TS_COL].iloc[-1]}")
    print(f"test : {te[C.TS_COL].iloc[0]} → {te[C.TS_COL].iloc[-1]}")
    print(f"verify_target max_err = {verify_target(full, tr):.2e}")
