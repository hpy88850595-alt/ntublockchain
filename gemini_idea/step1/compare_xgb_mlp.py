"""
XGBoost + MLP 对比 (compare_xgb_mlp.py)
=======================================
读取 outputs/pred_*.npz（需先 `python train.py --force --models xgb,mlp`），在同一 5 折与同一后处理
（固定权重、参考期标准化、融合截断 ±3、× causal_sigma^0.5）下比较：
  - xgb、mlp 单模；
  - xgb + mlp 对半融合（本次要试的方案）；
  - 现有 4 模型先验融合（cat/lgb/ridge/regime_ridge = .3/.3/.2/.2，即当前 submission.csv 的方案）；
  - 全部 6 个模型融合（.15/.15/.15/.15/.2/.2）。
不搜索权重，不改动 submission.csv / model.pkl。xgb+mlp 的 test 预测另存 submission_xgb_mlp.csv，6 模型的存 submission_6model.csv。
用法：python compare_xgb_mlp.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config as C
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results
from ensemble import BLEND_CLIP, P, RATIO_HI, RATIO_LO, final_pred
from train import load_matrix

BLENDS = {
    "xgb + mlp（50/50）": {"xgb": 0.5, "mlp": 0.5},
    "现有 4 模型（cat/lgb/ridge/regime）": {"cat": 0.3, "lgb": 0.3, "ridge": 0.2, "regime_ridge": 0.2},
    "全部 6 模型": {"cat": 0.15, "lgb": 0.15, "xgb": 0.15, "mlp": 0.15, "ridge": 0.2, "regime_ridge": 0.2},
    "xgb + mlp2（50/50）": {"xgb": 0.5, "mlp2": 0.5},
    "6 模型（mlp2 替换 mlp）": {"cat": 0.15, "lgb": 0.15, "xgb": 0.15, "mlp2": 0.15, "ridge": 0.2, "regime_ridge": 0.2},
}


def main() -> int:
    out_dir = C.PKG_DIR / "outputs"
    train, _, _, i0, feats = load_matrix()
    y = train[C.TARGET_COL].to_numpy()
    sigma = feats["causal_sigma"].to_numpy()
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    names = ["cat", "lgb", "xgb", "mlp", "mlp2", "mlp2base", "ridge", "regime_ridge"]
    pr = {n: np.load(out_dir / f"pred_{n}.npz") for n in names}
    oof = {n: pr[n]["oof"] for n in names}

    def z_oof(n, k, va):                     # 第 k 折用 0..k-1 折 OOF 的统计量；F0 用自身预测（无标签）
        ref = np.concatenate([oof[n][v] for _, v in folds[:k]]) if k else oof[n][va]
        return (oof[n][va] - ref.mean()) / ref.std()

    def blend_oof(wd):
        out = np.full(i0, np.nan)
        for k, (_, va) in enumerate(folds):
            Z = np.column_stack([z_oof(n, k, va) for n in wd])
            out[va] = final_pred(Z, np.array(list(wd.values())), sigma[va])
        return out

    rows = [evaluate_oof(y, oof[n], folds, f"{n}（单模）") for n in ("xgb", "mlp", "mlp2base", "mlp2", "cat", "lgb")]
    bl_oof = {k: blend_oof(w) for k, w in BLENDS.items()}
    rows += [evaluate_oof(y, o, folds, k) for k, o in bl_oof.items()]
    rows14 = [evaluate_oof(y, o, folds[1:], k + " F1–F4") for k, o in bl_oof.items()]
    md_all = format_results(rows)
    print(md_all)
    for r in rows14:
        print(f"{r['name']}: Mean {r['mean']:+.4f}  Mean−Std {r['mean_minus_std']:+.4f}  Pooled {r['pooled_rho']:+.4f}")

    # ---- test：方案 A（final）/ B（bagged），比值检查 ----------------------------------
    ratios, ZA, ZB, ref = {}, {}, {}, {}
    for n in names:
        pooled = np.concatenate([oof[n][va] for _, va in folds])
        ref[n] = (pooled.mean(), pooled.std())
        ratios[n] = (pr[n]["test"].std() / ref[n][1], pr[n]["test_bagged"].std() / ref[n][1])
        ZA[n] = (pr[n]["test"] - ref[n][0]) / ref[n][1]
        ZB[n] = (pr[n]["test_bagged"] - ref[n][0]) / ref[n][1]
    print("\ntest_std / oof_std（A=final, B=bagged）：" + "  ".join(f"{n}={a:.2f}/{b:.2f}" for n, (a, b) in ratios.items()))

    sample = pd.read_csv(C.PKG_DIR.parents[1] / "sample_submission.csv")
    assert (sample["Timestamp"].to_numpy() == feats.index[i0:].strftime("%Y-%m-%d %H:%M:%S").to_numpy()).all()
    test_preds = {}
    for k, wd in BLENDS.items():
        w = np.array(list(wd.values()))
        okA = all(RATIO_LO <= ratios[n][0] <= RATIO_HI for n in wd)
        Z = ZA if okA else ZB
        test_preds[k] = final_pred(np.column_stack([Z[n] for n in wd]), w, sigma[i0:])
        print(f"{k}: 采用方案 {'A' if okA else 'B'}，test 预测 std={test_preds[k].std():.3e}")
    for key, fn in (("xgb + mlp（50/50）", "submission_xgb_mlp.csv"), ("全部 6 模型", "submission_6model.csv")):
        s = pd.DataFrame({sample.columns[0]: sample.iloc[:, 0].to_numpy(), sample.columns[1]: test_preds[key]})
        assert np.isfinite(s.iloc[:, 1]).all() and s.iloc[:, 1].std() > 0 and len(s) == C.TEST_ROWS
        s.to_csv(C.PKG_DIR / fn, index=False)
    cur = pd.read_csv(C.PKG_DIR / "submission.csv").iloc[:, 1].to_numpy()
    corr = {k: float(np.corrcoef(cur, v)[0, 1]) for k, v in test_preds.items()}
    print("与当前 submission.csv 的 test 预测相关系数：", {k: round(v, 3) for k, v in corr.items()})

    L = ["# XGBoost + MLP 对比（固定权重，p=0.5，同一 5 折）", "", md_all, "", "## F1–F4", "",
         "| 方案 | Mean | Mean−Std | Pooled ρ |", "|---|---|---|---|"]
    L += [f"| {r['name']} | {r['mean']:+.4f} | {r['mean_minus_std']:+.4f} | {r['pooled_rho']:+.4f} |" for r in rows14]
    L += ["", "## test_std / oof_std", "", "| 模型 | A（final） | B（bagged） | 5 折配置 | final 设置 |", "|---|---|---|---|---|"]
    for n in names:
        L.append(f"| {n} | {ratios[n][0]:.2f} | {ratios[n][1]:.2f} | {str(pr[n]['fold_config'])} | {str(pr[n]['final_setting'])} |")
    L += ["", "## test 预测与当前 submission.csv 的相关系数", ""] + [f"- {k}：{v:.3f}" for k, v in corr.items()]
    (C.REPORT_DIR / "cv_xgb_mlp.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
