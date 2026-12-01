"""
Step 3 / Walk-Forward 稳健融合与交付 (ensemble.py)
==================================================
流程
 1. 读取 train.py 产出的 OOF / test 预测。
 2. 参考期标准化：每个单模的预测减均值除标准差；第 k 折用「第 0..k-1 折 OOF 的统计量」（F0 无历史，只能用自身预测的
    无标签统计量），test 用 F0..F4 全部 OOF 的统计量。统计量只来自预测值本身，不含任何标签。
 3. SLSQP 优化权重，目标 mean_fold_rho − 0.75·std_fold_rho − 0.05·Σ(w − w_prior)²，带各模型边界与 Σw=1。
 4. 融合 → 截断 ±3 → 乘 causal_sigma^p，p ∈ {0, 0.5, 0.7, 1.0}，对每个 p 优化权重后按目标值选 p。
 5. 严格 walk-forward：第 k 折的 (w, p) 只用第 0..k-1 折优化；F0 无历史，使用先验权重与 p=0.5（单列标注）。
 6. 用全部 5 折优化最终 (w, p)，生成 submission.csv 与 model.pkl，并从 model.pkl 重新预测一遍核对。

用法：python ensemble.py [--quick]
"""
from __future__ import annotations

import argparse
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config as C
import features as FE
import models as M
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results, pearson
from train import load_matrix

ORDER = ["cat", "lgb", "ridge", "regime_ridge"]
P_GRID = [0.0, 0.5, 0.7, 1.0]
assert max(P_GRID) < 2
BLEND_CLIP = 3.0
LAMBDA_STD = 0.75
LAMBDA_PRIOR = 0.05
P_DEFAULT = 0.5


def standardize(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (pred - ref.mean()) / ref.std()


def final_pred(Z: np.ndarray, w: np.ndarray, sigma: np.ndarray, p: float) -> np.ndarray:
    """融合后的标准化预测 → 截断 ±3 → × σ^p。"""
    return np.clip(Z @ w, -BLEND_CLIP, BLEND_CLIP) * sigma ** p


def objective(w, p, Zs, ys, sigs, prior) -> float:
    rhos = np.array([pearson(y, final_pred(Z, w, s, p)) for Z, y, s in zip(Zs, ys, sigs)])
    return float(rhos.mean() - LAMBDA_STD * rhos.std() - LAMBDA_PRIOR * np.sum((w - prior) ** 2))


def optimize(Zs, ys, sigs, prior, bounds):
    """对每个 p 做 SLSQP，返回 (最优 w, 最优 p, 目标值, 各 p 的目标值)。"""
    best, table = None, {}
    for p in P_GRID:
        r = minimize(lambda w: -objective(w, p, Zs, ys, sigs, prior), prior, method="SLSQP", bounds=bounds,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                     options=dict(maxiter=300, ftol=1e-10))
        w = r.x if r.success and np.all(np.isfinite(r.x)) else prior
        val = objective(w, p, Zs, ys, sigs, prior)
        table[p] = val
        if best is None or val > best[2]:
            best = (w, p, val)
    return best[0], best[1], best[2], table


def predict_with_bundle(bundle: dict, ohlcv: pd.DataFrame, n_rows: int) -> np.ndarray:
    """用 model.pkl 里的东西，从原始 OHLCV 重新算最后 n_rows 行的最终预测。"""
    feats = FE.build_features(ohlcv)
    sigma = feats["causal_sigma"].to_numpy()[-n_rows:]
    Z = np.column_stack([
        (bundle["models"][n].predict(feats[bundle["features"][n]].to_numpy(float)[-n_rows:])
         - bundle["ref_stats"][n][0]) / bundle["ref_stats"][n][1]
        for n in bundle["order"]])
    return final_pred(Z, np.asarray([bundle["weights"][n] for n in bundle["order"]]), sigma, bundle["p"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="读取 outputs_quick/，结果写到 outputs_quick/")
    args = ap.parse_args(argv)
    out_dir = C.PKG_DIR / ("outputs_quick" if args.quick else "outputs")

    train, test, full, i0, feats = load_matrix()
    y = train[C.TARGET_COL].to_numpy()
    sigma = feats["causal_sigma"].to_numpy()
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    K = len(folds)
    specs = M.make_specs(args.quick)
    preds = {n: np.load(out_dir / f"pred_{n}.npz") for n in ORDER}
    oof = {n: preds[n]["oof"] for n in ORDER}
    prior = np.array([specs[n].prior_weight for n in ORDER])
    bounds = [specs[n].bounds for n in ORDER]
    assert abs(prior.sum() - 1) < 1e-12 and all(lo <= p <= hi for p, (lo, hi) in zip(prior, bounds))

    # ---- 参考期标准化（第 k 折只用 0..k-1 折的预测统计量；F0 用自身预测）-------------------
    Z = []                                           # Z[k]: (n_val, n_models)
    for k, (_, va) in enumerate(folds):
        cols = []
        for n in ORDER:
            ref = np.concatenate([oof[n][v] for _, v in folds[:k]]) if k else oof[n][va]
            cols.append(standardize(oof[n][va], ref))
        Z.append(np.column_stack(cols))
    ys = [y[va] for _, va in folds]
    sigs = [sigma[va] for _, va in folds]

    # ---- Walk-forward -----------------------------------------------------------------
    wf_oof = np.full(i0, np.nan)
    prior_oof = np.full(i0, np.nan)
    log = []
    for k, (_, va) in enumerate(folds):
        if k == 0:
            w, p, tab = prior, P_DEFAULT, {}
        else:
            w, p, _, tab = optimize(Z[:k], ys[:k], sigs[:k], prior, bounds)
        wf_oof[va] = final_pred(Z[k], w, sigs[k], p)
        prior_oof[va] = final_pred(Z[k], prior, sigs[k], P_DEFAULT)
        log.append((k, w, p))
        print(f"F{k}: p={p}  w=" + ", ".join(f"{n}={x:.3f}" for n, x in zip(ORDER, w))
              + ("  (无历史，先验权重)" if k == 0 else ""), flush=True)

    res = [evaluate_oof(y, oof[n], folds, f"{n}（单模原始预测）") for n in ORDER]
    res.append(evaluate_oof(y, prior_oof, folds, "先验权重 + p=0.5（未优化）"))
    wf_all = evaluate_oof(y, wf_oof, folds, "Walk-forward 融合（F0 用先验）")
    wf_14 = evaluate_oof(y, wf_oof, folds[1:], "Walk-forward 融合（仅 F1–F4）")
    res_md = format_results(res + [wf_all])
    sum14 = (f"\nF1–F4（真正经过 walk-forward 优化的折）：Mean {wf_14['mean']:+.4f}，Std {wf_14['std']:.4f}，"
             f"Mean−Std {wf_14['mean_minus_std']:+.4f}，Pooled OOF ρ {wf_14['pooled_rho']:+.4f}\n")
    prior14 = evaluate_oof(y, prior_oof, folds[1:], "prior F1-F4")
    sum14 += (f"同折先验基线 F1–F4：Mean {prior14['mean']:+.4f}，Mean−Std {prior14['mean_minus_std']:+.4f}，"
              f"Pooled {prior14['pooled_rho']:+.4f}\n")
    print("\n" + res_md + "\n" + sum14)

    # ---- 最终 (w, p)：用全部 5 折优化 ---------------------------------------------------
    w_fin, p_fin, val_fin, tab_fin = optimize(Z, ys, sigs, prior, bounds)
    print("最终融合（F0..F4 优化）：p=%s  目标值=%.4f  各 p 目标值=%s" %
          (p_fin, val_fin, {k: round(v, 4) for k, v in tab_fin.items()}))
    print("最终权重：", {n: round(float(x), 3) for n, x in zip(ORDER, w_fin)})

    # ---- 测试集预测 ---------------------------------------------------------------------
    ref_stats, Zt = {}, []
    for n in ORDER:
        pooled = np.concatenate([oof[n][va] for _, va in folds])
        ref_stats[n] = (float(pooled.mean()), float(pooled.std()))
        t = preds[n]["test"]
        Zt.append((t - ref_stats[n][0]) / ref_stats[n][1])
        print(f"  {n}: OOF 参考期 σ={ref_stats[n][1]:.4f}，test 预测 σ={t.std():.4f}（比值 {t.std() / ref_stats[n][1]:.2f}）")
    Zt = np.column_stack(Zt)
    pred_test = final_pred(Zt, w_fin, sigma[i0:], p_fin)

    # ---- 交付物 -------------------------------------------------------------------------
    sample = pd.read_csv(C.PKG_DIR.parents[1] / "sample_submission.csv") if (C.PKG_DIR.parents[1] / "sample_submission.csv").exists() \
        else pd.read_csv(C.DATA_DIR_CANDIDATES[0] / "sample_submission.csv")
    assert len(sample) == C.TEST_ROWS == len(pred_test)
    assert (sample["Timestamp"].to_numpy() == feats.index[i0:].strftime("%Y-%m-%d %H:%M:%S").to_numpy()).all(), \
        "sample_submission 的时间戳与 test 不一致"
    sub = pd.DataFrame({sample.columns[0]: sample.iloc[:, 0].to_numpy(), sample.columns[1]: pred_test})
    assert list(sub.columns) == list(sample.columns)
    assert np.isfinite(sub.iloc[:, 1]).all(), "submission 含 NaN/Inf"
    assert sub.iloc[:, 1].std() > 0, "submission 标准差为 0"
    dest = out_dir if args.quick else C.PKG_DIR
    sub.to_csv(dest / "submission.csv", index=False)

    bundle = dict(
        seed=C.SEED, order=ORDER, weights={n: float(x) for n, x in zip(ORDER, w_fin)}, p=float(p_fin),
        p_grid=P_GRID, blend_clip=BLEND_CLIP, ref_stats=ref_stats, train_start="2017-01-01",
        models={n: pickle.load(open(out_dir / f"final_{n}.pkl", "rb"))["model"] for n in ORDER},
        features={n: [str(c) for c in preds[n]["cols"]] for n in ORDER},
        clip={n: specs[n].clip for n in ORDER}, feature_builder="features.build_features",
        walk_forward=[dict(fold=k, p=p, w={n: float(x) for n, x in zip(ORDER, w)}) for k, w, p in log],
    )
    with open(dest / "model.pkl", "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 从 model.pkl 重新预测，与 submission 对账
    with open(dest / "model.pkl", "rb") as f:
        re = pickle.load(f)
    again = predict_with_bundle(re, full, C.TEST_ROWS)
    diff = float(np.max(np.abs(again - sub.iloc[:, 1].to_numpy())))
    assert diff < 1e-9, f"model.pkl 重算与 submission 不一致: {diff}"
    print(f"\nsubmission.csv：{len(sub)} 行，列 {list(sub.columns)}，mean={pred_test.mean():+.3e} std={pred_test.std():.3e}；"
          f"model.pkl 重算对账 max|diff|={diff:.1e}")

    md = ["# Step 3 融合 CV 报告（walk-forward）", "", res_md, "", sum14, "",
          "## 每折使用的 (w, p)", "", "| 折 | p | " + " | ".join(ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    md += [f"| F{k} | {p} | " + " | ".join(f"{x:.3f}" for x in w) + " |" for k, w, p in log]
    md += ["", f"最终（F0..F4 优化）：p={p_fin}，权重 " + ", ".join(f"{n}={x:.3f}" for n, x in zip(ORDER, w_fin))]
    (dest / "reports" if not args.quick else out_dir).mkdir(exist_ok=True)
    ((dest / "reports" if not args.quick else out_dir) / "cv_ensemble.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
