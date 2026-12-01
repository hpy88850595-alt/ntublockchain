"""
双保险未来信息泄露自检 (leakage.py)
====================================
1) 静态源码扫描：忽略注释与字符串后，对 features.py 源码匹配高危模式，命中即报错。
2) 未来篡改单元测试：在 5 个截断点 t 上，对 t 之后的 OHLCV 分别做
     nan      —— 全置 NaN
     noise    —— 替换为（远大于真实量级的）随机高斯噪声
     truncate —— 直接删除 t 之后所有行
   再重算特征，要求第 0..t 行与完整数据的结果逐位一致（max_diff == 0，NaN 位置也须一致）。
   noise/nan 另外断言 t 之后的特征确实变了（否则测试是空转）。
并带负例自测：故意泄露的特征必须被两道检查抓到，证明检测器有效。

用法：python leakage.py [--features features.py]   通过返回 0，失败返回 1，并写 reports/leakage_audit.md
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tokenize
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# 1) 静态源码扫描
# ---------------------------------------------------------------------------
DANGEROUS = [  # (名称, 正则)
    ("shift(-", r"\.shift\(\s*(?:periods\s*=\s*)?-"),
    ("bfill", r"\bbfill\b|\bbackfill\b"),
    ("center=True", r"center\s*=\s*True"),
    (".fit(", r"\.fit\s*\(|\.fit_transform\s*\("),
    ("interpolate(", r"\.interpolate\s*\("),
    ("反向切片 [::-1]", r"\[\s*::\s*-1\s*\]"),
    ("qcut(", r"\bqcut\s*\("),
]


def _strip_comments_and_strings(src: str) -> str:
    """把注释与字符串字面量（含 docstring）替换为空格，保留行列位置。"""
    lines = src.splitlines(keepends=True)
    grid = [list(l) for l in lines]
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            (r0, c0), (r1, c1) = tok.start, tok.end
            for r in range(r0, r1 + 1):
                a = c0 if r == r0 else 0
                b = c1 if r == r1 else len(grid[r - 1])
                for c in range(a, min(b, len(grid[r - 1]))):
                    if grid[r - 1][c] != "\n":
                        grid[r - 1][c] = " "
    return "".join("".join(row) for row in grid)


def static_scan_source(src: str) -> list[dict]:
    code = _strip_comments_and_strings(src)
    hits = []
    for i, line in enumerate(code.splitlines(), 1):
        for name, pat in DANGEROUS:
            if re.search(pat, line):
                hits.append(dict(line=i, pattern=name, code=src.splitlines()[i - 1].strip()))
    return hits


def static_scan(path: str | Path) -> list[dict]:
    return static_scan_source(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 2) 未来篡改单元测试
# ---------------------------------------------------------------------------
FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


def pick_cut_points(n: int, test_start_idx: int) -> list[int]:
    """5 个截点：test 起点，以及测试期 25%/50%(中段)/75%/95% 处。"""
    m = n - test_start_idx
    return [test_start_idx] + [test_start_idx + int(m * q) for q in (0.25, 0.50, 0.75, 0.95)]


def _tamper(ohlcv: pd.DataFrame, t: int, mode: str, rng: np.random.Generator) -> pd.DataFrame:
    if mode == "truncate":
        return ohlcv.iloc[: t + 1].copy()
    out = ohlcv.copy()
    k = len(out) - (t + 1)
    if mode == "nan":
        out.iloc[t + 1:, :] = np.nan
    elif mode == "noise":
        past = ohlcv.iloc[: t + 1]
        mu, sd = past.mean().to_numpy(), past.std().to_numpy()
        out.iloc[t + 1:, :] = mu + 10.0 * sd * rng.standard_normal((k, out.shape[1]))
    else:
        raise ValueError(mode)
    return out


def _max_diff(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, int, int]:
    """(有限值上的最大绝对差, NaN 位置不一致的单元格数, 存在任何不一致的列数 mismatched_cols)。
    要求三者均为 0。"""
    assert a.shape == b.shape and list(a.columns) == list(b.columns), "特征形状/列名不一致"
    x, y = a.to_numpy(float), b.to_numpy(float)
    nan_mis = int((np.isnan(x) != np.isnan(y)).sum())
    both = np.isfinite(x) & np.isfinite(y)
    md = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
    bad = ((x != y) & ~(np.isnan(x) & np.isnan(y))).any(axis=0)       # 逐列：值不同或 NaN 位置不同
    return md, nan_mis, int(bad.sum())


def future_tamper_test(build_features: FeatureFn, ohlcv: pd.DataFrame, test_start_idx: int,
                       cut_points: list[int] | None = None, seed: int = C.SEED) -> list[dict]:
    cut_points = cut_points or pick_cut_points(len(ohlcv), test_start_idx)
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        full = build_features(ohlcv)
        assert len(full) == len(ohlcv) and full.index.equals(ohlcv.index), "特征行必须与输入行一一对应"
        rows = []
        for t in cut_points:
            ref = full.iloc[: t + 1]
            for mode in ("nan", "noise", "truncate"):
                feats = build_features(_tamper(ohlcv, t, mode, rng))
                md, nm, mc = _max_diff(ref, feats.iloc[: t + 1])
                if mode == "truncate":
                    live = len(feats) == t + 1                        # 行数必须恰为 t+1
                else:                                                  # 空转检查：篡改区特征确实变了
                    md_fut, nm_fut, _ = _max_diff(full.iloc[t + 1:], feats.iloc[t + 1:])
                    live = (md_fut > 0) or (nm_fut > 0)
                rows.append(dict(cut=t, ts=str(ohlcv.index[t]), mode=mode, n_rows=t + 1,
                                 max_diff=md, nan_mismatch=nm, mismatched_cols=mc, live=bool(live),
                                 passed=bool(md == 0.0 and nm == 0 and mc == 0 and live)))
    return rows


# ---------------------------------------------------------------------------
# 负例自测：故意泄露的特征必须被抓到
# ---------------------------------------------------------------------------
def _leaky_shift(o):   return pd.DataFrame({"x": np.log(o["Close"]).diff().shift(-1)}, index=o.index)
def _leaky_center(o):  return pd.DataFrame({"x": o["Close"].rolling(5, center=True, min_periods=1).mean()}, index=o.index)
def _leaky_global(o):  return pd.DataFrame({"x": (o["Close"] - o["Close"].mean()) / o["Close"].std()}, index=o.index)
def _leaky_bfill(o):   return pd.DataFrame({"x": o["Close"].where(o.index.minute != 0).bfill()}, index=o.index)

NEGATIVE_CONTROLS = {
    "shift(-1)": (_leaky_shift, "x = ret.shift(-1)"),
    "center=True": (_leaky_center, "rolling(5, center=True)"),
    "全样本 z-score": (_leaky_global, "(x - x.mean())/x.std()"),
    "bfill": (_leaky_bfill, "x.bfill()"),
}


def self_test(ohlcv: pd.DataFrame, test_start_idx: int) -> list[dict]:
    """负例：动态篡改测试 + 静态扫描都应报警（全样本 z-score 属动态可见、静态不可见的典型）。"""
    out = []
    # 为速度只用尾部 3000 行子集做动态负例；截点取 test 起点与中段
    sub = ohlcv.iloc[-3000:]
    ts0 = len(sub) - (len(ohlcv) - test_start_idx)
    cuts = [ts0, ts0 + (len(sub) - ts0) // 2]
    static_src = {
        "shift(-1)": "x = r.shift(-1)", "center=True": "r.rolling(5, center=True).mean()",
        "全样本 z-score": "z = (x - x.mean()) / x.std()", "bfill": "x.bfill()",
    }
    for name, (fn, _) in NEGATIVE_CONTROLS.items():
        rows = future_tamper_test(fn, sub, ts0, cuts)
        dyn = any(not r["passed"] for r in rows)
        stat = bool(static_scan_source(static_src[name]))
        out.append(dict(control=name, dynamic_caught=dyn, static_caught=stat, caught=dyn or stat))
    return out


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def audit(features_path: str | Path, build_features: FeatureFn, ohlcv: pd.DataFrame,
          test_start_idx: int, with_self_test: bool = True) -> tuple[bool, str]:
    hits = static_scan(features_path)
    rows = future_tamper_test(build_features, ohlcv, test_start_idx)
    neg = self_test(ohlcv, test_start_idx) if with_self_test else []
    ok_static = not hits
    ok_dyn = all(r["passed"] for r in rows)
    ok_neg = all(r["caught"] for r in neg)
    ok = ok_static and ok_dyn and ok_neg

    L = ["# 未来信息泄露审计报告", "",
         f"- 被审计文件：`{Path(features_path).name}`",
         f"- 数据：{len(ohlcv):,} 行（test_start_idx = {test_start_idx:,}），特征数 {build_features(ohlcv.iloc[:200]).shape[1]}",
         f"- **总判定：{'PASS ✅' if ok else 'FAIL ❌'}**", "",
         f"## 1. 静态源码扫描 —— {'PASS' if ok_static else 'FAIL'}", "",
         "扫描模式：" + "、".join(f"`{n}`" for n, _ in DANGEROUS) + "（已忽略注释与字符串）。", ""]
    if hits:
        L += ["| 行 | 模式 | 代码 |", "|---|---|---|"] + [f"| {h['line']} | `{h['pattern']}` | `{h['code']}` |" for h in hits]
    else:
        L.append("未发现高危模式。")
    L += ["", f"## 2. 未来篡改单元测试 —— {'PASS' if ok_dyn else 'FAIL'}", "",
          "要求：截点及之前所有行的特征与完整数据结果逐位一致（`max_diff == 0`、`mismatched_cols == 0`，NaN 位置一致）；"
          "`live` 表示篡改区的特征确实发生了变化（truncate 则为行数恰为 t+1），避免测试空转。", "",
          "| 截点 idx | 时间戳 | 模式 | 比较行数 | max_diff | NaN 不一致 | mismatched_cols | live | 结果 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['cut']:,} | {r['ts']} | {r['mode']} | {r['n_rows']:,} | {r['max_diff']:.1e} | "
                 f"{r['nan_mismatch']} | {r['mismatched_cols']} | {'✓' if r['live'] else '✗'} | {'PASS' if r['passed'] else '**FAIL**'} |")
    if neg:
        L += ["", f"## 3. 检测器负例自测 —— {'PASS' if ok_neg else 'FAIL'}", "",
              "故意泄露的特征必须被至少一道检查抓到（否则说明审计器本身失效）。", "",
              "| 泄露方式 | 篡改测试抓到 | 静态扫描抓到 | 结论 |", "|---|---|---|---|"]
        for r in neg:
            L.append(f"| {r['control']} | {'是' if r['dynamic_caught'] else '否'} | "
                     f"{'是' if r['static_caught'] else '否'} | {'已捕获' if r['caught'] else '**漏检**'} |")
    L += ["", "> 说明：全样本统计量（如全局均值/方差标准化）静态扫描看不见，只有篡改测试能抓到——这正是需要双保险的原因。"]
    return ok, "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PKG_DIR / "features.py"))
    ap.add_argument("--no-self-test", action="store_true")
    args = ap.parse_args(argv)

    import importlib.util
    from data import concat_train_test, load_test, load_train

    spec = importlib.util.spec_from_file_location("features_under_audit", args.features)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    full, i0 = concat_train_test(load_train(), load_test())
    ok, md = audit(args.features, mod.build_features, full, i0, with_self_test=not args.no_self_test)
    C.REPORT_DIR.mkdir(exist_ok=True)
    (C.REPORT_DIR / "leakage_audit.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
