"""
Step 2 运行脚本：构建特征 → 静态扫描 + 15 项未来篡改测试 → 单因子 IC / 符号一致性报告。
用法：CRYPTO_DATA_DIR=<数据目录> python run_features.py [--skip-audit]
审计失败（含任何 mismatched_cols != 0）立即退出码 1，不再输出 IC。
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import config as C
import features as FE
import leakage
from cv import PurgedEmbargoTimeSeriesSplit, pearson
from data import concat_train_test, load_test, load_train, split_at_test_start, verify_target


def factor_ic_report(feats: pd.DataFrame, y: np.ndarray, folds) -> pd.DataFrame:
    """单因子在每个验证折上的 Pearson IC；符号一致性 = 与均值同号的折数 / 折数。"""
    rows = []
    va_all = np.concatenate([va for _, va in folds])
    for col in FE.feature_columns(feats):
        x = feats[col].to_numpy()
        ic = np.array([pearson(y[va], x[va]) for _, va in folds])
        mean = ic.mean()
        rows.append(dict(feature=col, **{f"F{i}": v for i, v in enumerate(ic)},
                         mean=mean, std=ic.std(), icir=mean / ic.std() if ic.std() > 0 else 0.0,
                         sign_consist=int((np.sign(ic) == np.sign(mean)).sum()) if mean != 0 else 0,
                         pooled=pearson(y[va_all], x[va_all])))
    return pd.DataFrame(rows).sort_values("mean", key=np.abs, ascending=False).reset_index(drop=True)


def ic_markdown(rep: pd.DataFrame, k: int) -> str:
    fc = [f"F{i}" for i in range(k)]
    L = ["| 特征 | " + " | ".join(fc) + " | Mean IC | Std | ICIR | 符号一致 | Pooled ρ |",
         "|---|" + "---|" * (k + 5)]
    for r in rep.itertuples(index=False):
        d = r._asdict()
        L.append(f"| {d['feature']} | " + " | ".join(f"{d[f]:+.4f}" for f in fc) +
                 f" | {d['mean']:+.4f} | {d['std']:.4f} | {d['icir']:+.2f} | {d['sign_consist']}/{k} | {d['pooled']:+.4f} |")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-audit", action="store_true", help="跳过泄露审计（仅调试用）")
    args = ap.parse_args(argv)

    train, test = load_train(), load_test()
    full, i0 = concat_train_test(train, test)
    print(f"数据：train={len(train):,}  test={len(test):,}  test_start_idx={i0:,}  "
          f"Target 复核 max_err={verify_target(full, train):.1e}")

    t0 = time.time()
    feats = FE.build_features(full)
    cols = FE.feature_columns(feats)
    print(f"特征：{len(cols)} 个 z_* + causal_sigma，构建耗时 {time.time() - t0:.1f}s")

    # ---- 基本健康检查 ---------------------------------------------------------
    assert not set(FE.RAW_COLS) & set(feats.columns)
    z = feats[cols].to_numpy()
    assert np.isfinite(z).all() and np.abs(z).max() <= FE.Z_CLIP + 1e-12, "z 特征含 NaN/inf 或超出 ±5"
    assert feats["causal_sigma"].min() >= FE.SIGMA_FLOOR and np.isfinite(feats["causal_sigma"]).all()
    warm = feats[cols].iloc[: FE.Z_WIN]
    assert (warm.to_numpy() == 0.0).all(), "预热期应全为常数 0.0"
    _, feats_test = split_at_test_start(feats, i0)
    print(f"健康检查通过：无 NaN/inf、|z| ≤ 5、预热期（前 {FE.Z_WIN} 行）全 0；"
          f"test 段 z 特征饱和比例 {(np.abs(feats_test[cols].to_numpy()) >= FE.Z_CLIP).mean():.3%}")

    # ---- Step 1 审计 ----------------------------------------------------------
    if not args.skip_audit:
        ok, md = leakage.audit(FE.__file__, FE.build_features, full, i0)
        C.REPORT_DIR.mkdir(exist_ok=True)
        (C.REPORT_DIR / "leakage_audit.md").write_text(md, encoding="utf-8")
        rows = leakage.future_tamper_test(FE.build_features, full, i0)
        bad = sum(r["mismatched_cols"] for r in rows)
        print(f"泄露审计：静态扫描 + {len(rows)} 项篡改测试，Σ mismatched_cols = {bad}，"
              f"max_diff = {max(r['max_diff'] for r in rows):.1e} → {'PASS' if ok else 'FAIL'}")
        if not ok or bad:
            print(md)
            return 1

    # ---- 单因子 IC ------------------------------------------------------------
    y = train[C.TARGET_COL].to_numpy()
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(len(train))
    rep = factor_ic_report(feats.iloc[:i0], y, folds)
    md = ic_markdown(rep, len(folds))
    (C.REPORT_DIR / "feature_ic.md").write_text(
        "# 单因子 IC（5 个验证折 F0..F4，Pearson ρ vs Target）\n\n" + md + "\n", encoding="utf-8")
    print("\n单因子 IC（按 |Mean IC| 降序；完整表见 reports/feature_ic.md）\n")
    print(md)
    full_consist = int((rep["sign_consist"] == len(folds)).sum())
    print(f"\n汇总：{len(rep)} 个因子中 5/5 折符号一致 {full_consist} 个；"
          f"|Mean IC| > 0.01 的 {int((rep['mean'].abs() > 0.01).sum())} 个；"
          f"最大 |Mean IC| = {rep['mean'].abs().max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
