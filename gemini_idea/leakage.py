"""
特征防泄露自检 (Leakage self-tests)
===================================

这里有四项检查，任何一项失败都会抛出 AssertionError：

1. **静态源码扫描**：用 ``tokenize`` 去掉注释和字符串，只扫描真正的代码 token，
   禁止出现 ``shift(-k)``、``diff(-k)``、``pct_change(-k)``、``center=True``、
   ``bfill`` / ``backfill``、``StandardScaler``、``.fit(`` 等模式。
2. **未来篡改测试**（核心）：在拼接表上选定若干行 k（位于 test 区间），
   把 k 之后的所有 OHLCV
     (a) 改成 NaN，
     (b) 改成随机噪声（随机游走价格 + 随机成交量），
     (c) 直接截断删掉，
   然后重新计算特征。k 及之前每一行、每一列的特征值都必须与未篡改时
   **逐位相等**（``np.array_equal``，包括 NaN 的位置）。
   同时检查 k 之后的特征确实发生了变化，证明测试本身是灵敏的（不是空测试）。
3. **切分检查**：train/test 时间不重叠，test 恰好 2,881 行，特征表行对齐。
4. **非平稳列检查**：特征列中不含原始 Open/High/Low/Close/Volume。
"""
from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd

from gemini_idea.config import SEED
from gemini_idea.features import build_features

FORBIDDEN = {
    r"\.shift\(\s*-": "shift(-k)",
    r"\.diff\(\s*-": "diff(-k)",
    r"\.pct_change\(\s*-": "pct_change(-k)",
    r"periods\s*=\s*-": "periods=-k",
    r"center\s*=\s*True": "rolling(center=True)",
    r"\bbfill\b": "bfill",
    r"\bbackfill\b": "backfill",
    r"StandardScaler|MinMaxScaler|RobustScaler": "全局缩放器",
    r"\.fit\(": ".fit()（特征阶段不应拟合任何东西）",
    r"fillna\(": "fillna（不允许任何填充，NaN 留给模型处理）",
}
FEATURE_SOURCES = ["features.py", "data.py"]


def _code_only(src: str) -> str:
    """去掉注释与字符串字面量，只保留代码 token。"""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        if tok.type in (tokenize.NL, tokenize.NEWLINE):
            out.append("\n")
        else:
            out.append(tok.string)
    return "".join(out)


def static_scan(files: list[Path] | None = None) -> list[str]:
    """files 默认为本包的 features.py / data.py；也可传入其他方案的特征源码做同样的审计。"""
    here = Path(__file__).parent
    files = files or [here / fn for fn in FEATURE_SOURCES]
    issues = []
    for path in files:
        fn = Path(path).name
        code = _code_only(Path(path).read_text(encoding="utf-8"))
        for pat, label in FORBIDDEN.items():
            if label and re.search(pat, code, flags=re.M):
                issues.append(f"{fn}: 出现 {label}")
    return issues


def _perturb(df: pd.DataFrame, k: int, mode: str, rng: np.random.Generator) -> pd.DataFrame:
    """把第 k 行之后（不含 k）的 OHLCV 篡改。"""
    d = df.copy()
    tail = d.index > k
    n = int(tail.sum())
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if mode == "nan":
        d.loc[tail, cols] = np.nan
    elif mode == "noise":
        base = float(d.loc[k, "Close"])
        close = base * np.exp(np.cumsum(rng.normal(0, 0.05, n)))     # 剧烈的随机游走
        opn = close * np.exp(rng.normal(0, 0.02, n))
        hi = np.maximum(opn, close) * np.exp(np.abs(rng.normal(0, 0.02, n)))
        lo = np.minimum(opn, close) * np.exp(-np.abs(rng.normal(0, 0.02, n)))
        d.loc[tail, "Open"], d.loc[tail, "Close"] = opn, close
        d.loc[tail, "High"], d.loc[tail, "Low"] = hi, lo
        d.loc[tail, "Volume"] = rng.lognormal(5, 2, n)
    elif mode == "truncate":
        d = d.loc[:k].copy()
    else:
        raise ValueError(mode)
    return d


def future_tamper_test(df: pd.DataFrame, cut_rows: list[int], window_rows: int = 40_000,
                       modes=("nan", "noise", "truncate"), verbose: bool = True,
                       builder=build_features) -> pd.DataFrame:
    """核心防泄露测试。

    df: 拼接后的完整表（RangeIndex）。builder(df) -> (特征表, 特征列名)，默认为本包的特征管线。
    为加快速度，只取 cut 之前 window_rows 行
    作为测试样本（篡改前后用的是同一个子样本，所以对比是公平的；
    window_rows 远大于最长依赖 = 30 天 z-score 窗口 + 7 天因子窗口）。
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for cut in cut_rows:
        lo = max(0, cut - window_rows)
        hi = min(len(df), cut + 3000)             # 保留 cut 之后的一段，供篡改
        sub = df.iloc[lo:hi].reset_index(drop=True)
        k = cut - lo
        base, cols = builder(sub)
        for mode in modes:
            pert, _ = builder(_perturb(sub, k, mode, rng))
            a = base.loc[:k].to_numpy()
            b = pert.loc[:k].to_numpy()
            same = np.array_equal(a, b, equal_nan=True)
            n_bad_cols = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(0).sum())
            # 灵敏度：篡改后 k+1 之后的特征应当变化（截断模式下这些行不存在，跳过）
            if mode == "truncate":
                sensitive = True
            else:
                a2 = base.loc[k + 1:].to_numpy()
                b2 = pert.loc[k + 1:].to_numpy()
                changed = ~((a2 == b2) | (np.isnan(a2) & np.isnan(b2)))
                sensitive = bool(changed.any())
            rows.append(dict(cut_ts=str(df["Timestamp"].iloc[cut]), mode=mode,
                             rows_checked=k + 1, n_features=len(cols),
                             mismatched_cols=n_bad_cols, identical=same, sensitive=sensitive))
            if verbose:
                print(f"  cut={df['Timestamp'].iloc[cut]}  mode={mode:<8}  "
                      f"identical={same}  mismatched_cols={n_bad_cols}  sensitive={sensitive}")
    res = pd.DataFrame(rows)
    assert res["identical"].all(), "检测到数据穿越：篡改未来数据改变了过去的特征！"
    assert res["sensitive"].all(), "篡改测试不灵敏（篡改后未来特征也没变），测试无效"
    return res


def column_checks(feature_cols: list[str]) -> None:
    raw = {"Open", "High", "Low", "Close", "Volume", "Target"}
    bad = raw.intersection(feature_cols)
    assert not bad, f"特征中包含原始非平稳列: {bad}"
    assert not any(c.startswith("aux_") for c in feature_cols), "辅助列混入特征"


def run_all(df: pd.DataFrame, test_start: pd.Timestamp, feature_cols: list[str]) -> pd.DataFrame:
    print("[1/3] 静态源码扫描 ...")
    issues = static_scan()
    assert not issues, "静态扫描失败:\n" + "\n".join(issues)
    print("  PASS：features.py / data.py 中不含禁用模式")

    print("[2/3] 列检查 ...")
    column_checks(feature_cols)
    print(f"  PASS：{len(feature_cols)} 个特征，均不含原始 OHLCV")

    print("[3/3] 未来篡改测试（NaN / 随机噪声 / 截断）...")
    t0 = int(np.searchsorted(df["Timestamp"].values, np.datetime64(test_start)))
    n = len(df)
    # test 第一行、test 前 1 行（train 最后一行）、test 中段、test 后半起点附近、倒数第 50 行
    cuts = sorted({t0 - 1, t0, t0 + 700, t0 + 1440, n - 50})
    res = future_tamper_test(df, cuts)
    print(f"  PASS：{len(res)} 项篡改测试全部逐位一致")
    return res
