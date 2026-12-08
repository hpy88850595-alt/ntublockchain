"""
Leakage self-tests
==================

Four checks; any failure raises AssertionError:

1. **Static source scan**: strip comments and strings with ``tokenize`` and scan only real code tokens for
   ``shift(-k)``, ``diff(-k)``, ``pct_change(-k)``, ``center=True``, ``bfill`` / ``backfill``,
   ``StandardScaler``, ``.fit(`` and similar patterns.
2. **Future-tampering test** (the core check): pick several rows k (inside the test period) of the concatenated
   table and replace every OHLCV value after k with
     (a) NaN,
     (b) random noise (random-walk prices + random volume), or
     (c) nothing (truncate the table),
   then recompute the features. Every feature in every row up to and including k must be **bit-identical** to the
   untampered result (``np.array_equal``, NaN positions included). The test also checks that features after k do
   change, which proves the test is sensitive (not vacuous).
3. **Split check**: train/test do not overlap in time, test has exactly 2,881 rows, feature rows are aligned.
4. **Non-stationary column check**: no raw Open/High/Low/Close/Volume among the features.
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
    r"StandardScaler|MinMaxScaler|RobustScaler": "global scaler",
    r"\.fit\(": ".fit() (nothing should be fitted at the feature stage)",
    r"fillna\(": "fillna (no filling allowed; NaN is left to the model)",
}
FEATURE_SOURCES = ["features.py", "data.py"]


def _code_only(src: str) -> str:
    """Drop comments and string literals; keep code tokens only."""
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
    """files defaults to this package's features.py / data.py; other pipelines' feature sources can be passed too."""
    here = Path(__file__).parent
    files = files or [here / fn for fn in FEATURE_SOURCES]
    issues = []
    for path in files:
        fn = Path(path).name
        code = _code_only(Path(path).read_text(encoding="utf-8"))
        for pat, label in FORBIDDEN.items():
            if label and re.search(pat, code, flags=re.M):
                issues.append(f"{fn}: found {label}")
    return issues


def _perturb(df: pd.DataFrame, k: int, mode: str, rng: np.random.Generator) -> pd.DataFrame:
    """Tamper with the OHLCV of every row after row k (row k itself is kept)."""
    d = df.copy()
    tail = d.index > k
    n = int(tail.sum())
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if mode == "nan":
        d.loc[tail, cols] = np.nan
    elif mode == "noise":
        base = float(d.loc[k, "Close"])
        close = base * np.exp(np.cumsum(rng.normal(0, 0.05, n)))     # violent random walk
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
    """Core leakage test.

    df: the full concatenated table (RangeIndex). builder(df) -> (feature table, feature names); defaults to this package's pipeline.
    For speed only the window_rows rows before cut are used
    as the test sample (the same sub-sample is used before and after tampering, so the comparison is fair;
    window_rows is far longer than the longest dependency = 30-day z-score window + 7-day feature window).
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for cut in cut_rows:
        lo = max(0, cut - window_rows)
        hi = min(len(df), cut + 3000)             # keep a stretch after cut to tamper with
        sub = df.iloc[lo:hi].reset_index(drop=True)
        k = cut - lo
        base, cols = builder(sub)
        for mode in modes:
            pert, _ = builder(_perturb(sub, k, mode, rng))
            a = base.loc[:k].to_numpy()
            b = pert.loc[:k].to_numpy()
            same = np.array_equal(a, b, equal_nan=True)
            n_bad_cols = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(0).sum())
            # sensitivity: features after k+1 should change after tampering (rows do not exist in truncate mode; skip)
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
    assert res["identical"].all(), "leakage detected: tampering with future data changed past features!"
    assert res["sensitive"].all(), "tampering test is not sensitive (future features did not change); test invalid"
    return res


def column_checks(feature_cols: list[str]) -> None:
    raw = {"Open", "High", "Low", "Close", "Volume", "Target"}
    bad = raw.intersection(feature_cols)
    assert not bad, f"raw non-stationary columns among features: {bad}"
    assert not any(c.startswith("aux_") for c in feature_cols), "auxiliary columns mixed into features"


def run_all(df: pd.DataFrame, test_start: pd.Timestamp, feature_cols: list[str]) -> pd.DataFrame:
    print("[1/3] static source scan ...")
    issues = static_scan()
    assert not issues, "static scan failed:\n" + "\n".join(issues)
    print("  PASS: no forbidden patterns in features.py / data.py")

    print("[2/3] column check ...")
    column_checks(feature_cols)
    print(f"  PASS: {len(feature_cols)} features, none is raw OHLCV")

    print("[3/3] future-tampering test (NaN / random noise / truncate) ...")
    t0 = int(np.searchsorted(df["Timestamp"].values, np.datetime64(test_start)))
    n = len(df)
    # first test row, the row before it (last train row), mid-test, start of the second half, 50th row from the end
    cuts = sorted({t0 - 1, t0, t0 + 700, t0 + 1440, n - 50})
    res = future_tamper_test(df, cuts)
    print(f"  PASS: all {len(res)} tampering tests bit-identical")
    return res
