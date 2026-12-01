"""
Step 3 / 固定先验融合与交付 (ensemble.py)
==========================================
不再做 SLSQP 权重搜索和逐折 p 搜索：权重固定为先验，p 固定为 0.5。
 1. 参考期标准化：第 k 折用「第 0..k-1 折 OOF 预测」的均值/标准差（F0 无历史，用自身预测；统计量不含标签），
    test 用 F0..F4 全部 OOF 的统计量。
 2. 融合 → 截断 ±3 → × causal_sigma^0.5。
 3. 两套 test 预测：
      方案 A：final 模型（固定轮数、全量训练）；
      方案 B：CV-Bagging（5 个折内模型对 test 预测的等权平均）。
    CV 指标对 A/B 相同（OOF 不变）；两者的差别只在 test 预测的尺度/噪声，用 test_std/oof_std 比值检查。
 4. submission.csv 取 A（所有模型比值落在 [0.7, 1.3]）否则取 B；submission_A.csv / submission_B.csv 都会写出。
用法：python ensemble.py [--quick]
"""
from __future__ import annotations

import argparse
import pickle
import sys

import numpy as np
import pandas as pd

import config as C
import features as FE
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results
from train import load_matrix

ORDER = ["cat", "lgb", "ridge", "regime_ridge"]
PRIOR = {"cat": 0.30, "lgb": 0.30, "ridge": 0.20, "regime_ridge": 0.20}
P = 0.5
BLEND_CLIP = 3.0
RATIO_LO, RATIO_HI = 0.7, 1.3

# 修复前（上一版：树模型 L2 早停 + final 留 holdout；walk-forward SLSQP 权重 / p 搜索）的结果，取自上一次完整运行
BEFORE = {
    "single": {  # name: (Mean, Mean−Std, Pooled)
        "cat": (0.0141, -0.0008, 0.0139), "lgb": (0.0123, -0.0018, 0.0128),
        "ridge": (0.0179, 0.0051, 0.0165), "regime_ridge": (0.0162, 0.0049, 0.0159)},
    "prior_p05_F0_F4": (0.0183, 0.0064, 0.0180),
    "prior_p05_F1_F4": (0.0126, 0.0093, 0.0131),
    "walk_forward_F0_F4": (0.0174, 0.0050, 0.0062),
    "walk_forward_F1_F4": (0.0114, 0.0081, 0.0059),
    "test_ratio": {"cat": 0.09, "lgb": 0.10, "ridge": 1.04, "regime_ridge": 0.53},
}


def final_pred(Z: np.ndarray, w: np.ndarray, sigma: np.ndarray, p: float = P) -> np.ndarray:
    return np.clip(Z @ w, -BLEND_CLIP, BLEND_CLIP) * sigma ** p


def predict_with_bundle(bundle: dict, ohlcv: pd.DataFrame, n_rows: int) -> np.ndarray:
    """用 model.pkl 里的东西从原始 OHLCV 重新算最后 n_rows 行的最终预测（按 bundle['scheme'] 选 A / B）。"""
    feats = FE.build_features(ohlcv)
    sigma = feats["causal_sigma"].to_numpy()[-n_rows:]
    cols = []
    for n in bundle["order"]:
        X = feats[bundle["features"][n]].to_numpy(float)[-n_rows:]
        raw = (bundle["final_models"][n].predict(X) if bundle["scheme"] == "A"
               else np.mean([m.predict(X) for m in bundle["fold_models"][n]], axis=0))
        mu, sd = bundle["ref_stats"][n]
        cols.append((raw - mu) / sd)
    w = np.asarray([bundle["weights"][n] for n in bundle["order"]])
    return final_pred(np.column_stack(cols), w, sigma, bundle["p"])


def row(name, r):
    return f"| {name} | {r[0]:+.4f} | {r[1]:+.4f} | {r[2]:+.4f} |"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    out_dir = C.PKG_DIR / ("outputs_quick" if args.quick else "outputs")
    dest = out_dir if args.quick else C.PKG_DIR

    train, test, full, i0, feats = load_matrix()
    y = train[C.TARGET_COL].to_numpy()
    sigma = feats["causal_sigma"].to_numpy()
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    preds = {n: np.load(out_dir / f"pred_{n}.npz") for n in ORDER}
    oof = {n: preds[n]["oof"] for n in ORDER}
    w = np.array([PRIOR[n] for n in ORDER])
    assert abs(w.sum() - 1) < 1e-12

    # ---- OOF 标准化 + 固定权重融合 ----------------------------------------------------
    blend_oof = np.full(i0, np.nan)
    for k, (_, va) in enumerate(folds):
        cols = []
        for n in ORDER:
            ref = np.concatenate([oof[n][v] for _, v in folds[:k]]) if k else oof[n][va]
            cols.append((oof[n][va] - ref.mean()) / ref.std())
        blend_oof[va] = final_pred(np.column_stack(cols), w, sigma[va])
    singles = [evaluate_oof(y, oof[n], folds, f"{n}（单模原始预测）") for n in ORDER]
    b_all = evaluate_oof(y, blend_oof, folds, "固定先验融合（p=0.5）")
    b_14 = evaluate_oof(y, blend_oof, folds[1:], "固定先验融合 F1–F4")
    print(format_results(singles + [b_all]))
    print(f"F1–F4：Mean {b_14['mean']:+.4f}  Mean−Std {b_14['mean_minus_std']:+.4f}  Pooled {b_14['pooled_rho']:+.4f}")

    # ---- test：方案 A / B ------------------------------------------------------------
    ref_stats, ratios = {}, {"A": {}, "B": {}}
    ZA, ZB = [], []
    for n in ORDER:
        pooled = np.concatenate([oof[n][va] for _, va in folds])
        ref_stats[n] = (float(pooled.mean()), float(pooled.std()))
        for tag, key, Zl in (("A", "test", ZA), ("B", "test_bagged", ZB)):
            t = preds[n][key]
            ratios[tag][n] = float(t.std() / ref_stats[n][1])
            Zl.append((t - ref_stats[n][0]) / ref_stats[n][1])
    print("\ntest_std / oof_std：")
    for n in ORDER:
        print(f"  {n:13s} A(final)={ratios['A'][n]:.2f}  B(bagged)={ratios['B'][n]:.2f}")
    sig_te = sigma[i0:]
    pred = {"A": final_pred(np.column_stack(ZA), w, sig_te), "B": final_pred(np.column_stack(ZB), w, sig_te)}
    print(f"A 与 B 的 test 预测相关系数 = {np.corrcoef(pred['A'], pred['B'])[0, 1]:.3f}")
    ok_A = all(RATIO_LO <= r <= RATIO_HI for r in ratios["A"].values())
    scheme = "A" if ok_A else "B"
    bad = [n for n, r in ratios["A"].items() if not RATIO_LO <= r <= RATIO_HI]
    print(f"方案 A 比值{'全部在' if ok_A else '有越界 ' + str(bad) + '，不在'} [{RATIO_LO}, {RATIO_HI}] → submission.csv 采用方案 {scheme}")

    # ---- 交付物 ---------------------------------------------------------------------
    sp = C.PKG_DIR.parents[1] / "sample_submission.csv"
    sample = pd.read_csv(sp if sp.exists() else C.DATA_DIR_CANDIDATES[0] / "sample_submission.csv")
    assert len(sample) == C.TEST_ROWS
    assert (sample["Timestamp"].to_numpy() == feats.index[i0:].strftime("%Y-%m-%d %H:%M:%S").to_numpy()).all()

    def write(tag, path):
        sub = pd.DataFrame({sample.columns[0]: sample.iloc[:, 0].to_numpy(), sample.columns[1]: pred[tag]})
        assert list(sub.columns) == list(sample.columns) and len(sub) == C.TEST_ROWS
        assert np.isfinite(sub.iloc[:, 1]).all() and sub.iloc[:, 1].std() > 0
        sub.to_csv(path, index=False)
        return sub
    write("A", dest / "submission_A.csv")
    write("B", dest / "submission_B.csv")
    sub = write(scheme, dest / "submission.csv")

    finals = {n: pickle.load(open(out_dir / f"final_{n}.pkl", "rb")) for n in ORDER}
    bundle = dict(seed=C.SEED, order=ORDER, weights=dict(PRIOR), p=P, blend_clip=BLEND_CLIP, scheme=scheme,
                  ref_stats=ref_stats, train_start="2017-01-01", feature_builder="features.build_features",
                  features={n: finals[n]["features"] for n in ORDER}, clip={n: finals[n]["clip"] for n in ORDER},
                  final_models={n: finals[n]["model"] for n in ORDER},
                  fold_models={n: finals[n]["fold_models"] for n in ORDER},
                  fold_config={n: finals[n]["fold_config"] for n in ORDER},
                  final_setting={n: finals[n]["final_setting"] for n in ORDER}, test_std_ratio=ratios)
    with open(dest / "model.pkl", "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(dest / "model.pkl", "rb") as f:
        again = predict_with_bundle(pickle.load(f), full, C.TEST_ROWS)
    diff = float(np.max(np.abs(again - sub.iloc[:, 1].to_numpy())))
    assert diff < 1e-9, f"model.pkl 重算与 submission 不一致: {diff}"
    print(f"submission.csv（方案 {scheme}）：{len(sub)} 行，std={sub.iloc[:, 1].std():.3e}；model.pkl 重算对账 max|diff|={diff:.1e}")

    # ---- 报告 -----------------------------------------------------------------------
    after_single = {n: (s["mean"], s["mean_minus_std"], s["pooled_rho"]) for n, s in zip(ORDER, singles)}
    L = ["# Step 3 融合 CV 报告（固定先验权重 + p=0.5）", "",
         f"权重：{PRIOR}；p = {P}；融合后截断 ±{BLEND_CLIP}，再乘 causal_sigma^{P}。无任何权重 / p 搜索。", "",
         "## 修复前后（5 折 CV）", "",
         "修复前 = 上一版（L2 早停、final 留 10% holdout、walk-forward SLSQP + 逐折 p 搜索）；修复后 = 本版。",
         "", "| 方案 | Mean | Mean−Std | Pooled ρ |", "|---|---|---|---|"]
    for n in ORDER:
        L += [row(f"{n} 单模（前）", BEFORE["single"][n]), row(f"{n} 单模（后）", after_single[n])]
    L += [row("walk-forward 融合 F0–F4（前）", BEFORE["walk_forward_F0_F4"]),
          row("固定先验 + p=0.5 F0–F4（前，旧 OOF）", BEFORE["prior_p05_F0_F4"]),
          row("**固定先验 + p=0.5 F0–F4（后）**", (b_all["mean"], b_all["mean_minus_std"], b_all["pooled_rho"])),
          row("walk-forward 融合 F1–F4（前）", BEFORE["walk_forward_F1_F4"]),
          row("固定先验 + p=0.5 F1–F4（前，旧 OOF）", BEFORE["prior_p05_F1_F4"]),
          row("**固定先验 + p=0.5 F1–F4（后）**", (b_14["mean"], b_14["mean_minus_std"], b_14["pooled_rho"])),
          "", "## 逐折 ρ（修复后）", "", format_results(singles + [b_all]), "",
          "## test 预测标准差 / OOF 参考期标准差", "",
          "| 模型 | 修复前 final | 修复后 A（final） | 修复后 B（bagged） | 5 折配置 | final 设置 |", "|---|---|---|---|---|---|"]
    for n in ORDER:
        L.append(f"| {n} | {BEFORE['test_ratio'][n]:.2f} | {ratios['A'][n]:.2f} | {ratios['B'][n]:.2f} | "
                 f"{finals[n]['fold_config']} | {finals[n]['final_setting']} |")
    L += ["", f"submission.csv 采用方案 **{scheme}**（规则：A 的全部比值在 [{RATIO_LO}, {RATIO_HI}] 内取 A，否则取 B）；"
              f"A、B 的 test 预测相关系数 {np.corrcoef(pred['A'], pred['B'])[0, 1]:.3f}。"]
    rd = (dest / "reports") if not args.quick else out_dir
    rd.mkdir(exist_ok=True)
    (rd / "cv_ensemble.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
