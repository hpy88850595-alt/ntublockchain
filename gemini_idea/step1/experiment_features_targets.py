"""
特征 / 目标对照实验 (experiment_features_targets.py)
=====================================================
2 套特征 × 3 个训练目标 × 2 个模型（LightGBM、Ridge），同一 5 折 purged+embargoed CV，直接比较 OOF 预测对原始 Target 的 ρ。
  特征：v1（Step 2 的 60 维）| v2（+26 个新因子，共 86 维；features_v2.py）
  目标：1step      = clip(ln(C_{t+1}/C_t) / σ)                       （基线）
        multi124   = mean_{h∈{1,2,4}}  ln(C_{t+h}/C_t) / (σ·√h)      （多周期平均，去噪）
        multi1416  = mean_{h∈{1,4,16}} ln(C_{t+h}/C_t) / (σ·√h)
  多周期标签只用训练期自己的 Close 计算（不读 test 的 Close）；h ≤ 16 < purge+embargo = 97，折间无标签重叠。
  早停 / 选 alpha 一律在 inner holdout 上对「1 步目标」算 Pearson，保证三种目标按同一把尺子选模型。
预先声明的判读规则：只看 5 折 Mean、Mean−Std、Pooled ρ 以及「相对基线逐折是否更优」；差距小于单折 Std 的一半视为无差异。
用法：python experiment_features_targets.py     → reports/cv_features_targets.md、outputs/exp_*.npz
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config as C
import features_v2 as F2
import models as M
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results, pearson
from train import LGBPearson, MIN_ROUNDS, PATIENCE, TRAIN_START, _stop_point, load_matrix

HORIZONS = {"1step": [1], "multi124": [1, 2, 4], "multi1416": [1, 4, 16]}
assert max(max(h) for h in HORIZONS.values()) <= C.PURGE + C.EMBARGO


def make_targets(close: np.ndarray, sigma: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """训练期 n 行的各目标（未裁剪）。末尾取不到 t+h 的行为 NaN；只用 close[:n]。"""
    out = {}
    lc = np.log(close[:n])
    for name, hs in HORIZONS.items():
        acc = np.zeros(n)
        for h in hs:
            r = np.full(n, np.nan)
            r[: n - h] = lc[h:] - lc[: n - h]
            acc += r / (sigma[:n] * np.sqrt(h))
        out[name] = acc / len(hs)
    return out


class LGBEval(LGBPearson):
    """LGBPearson，但 holdout 的 Pearson 早停对 y_eval（1 步目标）计算。"""

    def fit(self, X, y, y_eval):
        import lightgbm as lgb
        tr, ho = M.inner_split(len(X))
        self.boosters, self.best_iters = [], []
        for s in self.seeds:
            p = dict(self.PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s, data_random_seed=s)
            dtr = lgb.Dataset(X[tr], y[tr], params=p, free_raw_data=False)
            dho = lgb.Dataset(X[ho], y_eval[ho], reference=dtr, params=p)
            hist = []

            def feval(preds, data):
                return "pearson", pearson(data.get_label(), preds), True

            def stopper(env, hist=hist):
                hist.append(env.evaluation_result_list[0][2])
                best_it, stop = _stop_point(hist, self.min_rounds, self.patience)
                if stop is not None:
                    raise lgb.callback.EarlyStopException(best_it - 1, env.evaluation_result_list)
            stopper.order = 30
            b = lgb.train(p, dtr, num_boost_round=self.max_rounds, valid_sets=[dho], feval=feval, callbacks=[stopper])
            self.boosters.append(b)
            self.best_iters.append(int(_stop_point(hist, self.min_rounds, self.patience)[0]))
        return self


def fit_predict_ridge(Xtr, ytr, yev, Xva, alphas=(1e2, 1e3, 1e4, 1e5)):
    tr, ho = M.inner_split(len(Xtr))
    sc = {a: pearson(yev[ho], Xtr[ho] @ (lambda cb: cb[0])(M.RidgeCV._solve(Xtr[tr], ytr[tr], a))
                     + M.RidgeCV._solve(Xtr[tr], ytr[tr], a)[1]) for a in alphas}
    a = max(sc, key=lambda k: (sc[k], k))
    coef, b = M.RidgeCV._solve(Xtr, ytr, a)
    return Xva @ coef + b, a


def main(report_only: bool = False):
    train, _, full, i0, feats1 = load_matrix()
    feats2 = F2.build_features_v2(full)
    assert (feats1["causal_sigma"].to_numpy() == feats2["causal_sigma"].to_numpy()).all()
    sigma = feats1["causal_sigma"].to_numpy()
    y_raw = train[C.TARGET_COL].to_numpy()
    tg = make_targets(full["Close"].to_numpy(), sigma, i0)
    y_ev = np.clip(tg["1step"], -8, 8)
    use = full.index[:i0] >= TRAIN_START
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    assert np.allclose(tg["1step"][:-1] * sigma[: i0 - 1], y_raw[:-1], atol=1e-12)     # 与给定 Target 一致

    fs1 = M.feature_sets(list(feats1.columns))
    zs2 = [c for c in feats2.columns if c.startswith("z_")]
    fs2 = {"all": zs2, "base": [c for c in zs2 if not c.startswith("z_inter_")]}
    sets = {"v1": (feats1, fs1), "v2": (feats2, fs2)}

    results, store = [], {}
    if report_only:                                   # 从已保存的 OOF 重建结果表（不重训）
        saved = np.load(C.PKG_DIR / "outputs" / "exp_features_targets.npz")
        for fname in sets:
            for model in ("ridge", "lgb"):
                for tname in HORIZONS:
                    results.append(evaluate_oof(y_raw, saved[f"{model}_{fname}_{tname}"], folds, f"{model}/{fname}/{tname}"))
    for fname, (F, fs) in ({} if report_only else sets).items():
        for model in ("ridge", "lgb"):
            X = F[fs["all" if model == "ridge" else "base"]].to_numpy(float)
            clip = 5.0 if model == "ridge" else 8.0
            for tname in HORIZONS:
                t0 = time.time()
                y = np.clip(tg[tname], -clip, clip)
                yev = np.clip(tg["1step"], -clip, clip)
                oof = np.full(i0, np.nan)
                cfg = []
                for tr, va in folds:
                    tr = tr[use[tr]]
                    assert np.isfinite(y[tr]).all(), "训练行的标签含 NaN（不应发生：折内训练行远离训练期末尾）"
                    if model == "ridge":
                        oof[va], a = fit_predict_ridge(X[tr], y[tr], yev[tr], X[va])
                        cfg.append(a)
                    else:
                        m = LGBEval().fit(X[tr], y[tr], yev[tr])
                        oof[va] = m.predict(X[va])
                        cfg.append(m.best_iters)
                name = f"{model}/{fname}/{tname}"
                r = evaluate_oof(y_raw, oof, folds, name)
                results.append(r)
                store[name] = oof
                print(f"{name:26s} F={np.round(r['fold_rho'], 4)} mean={r['mean']:+.4f} m−s={r['mean_minus_std']:+.4f} "
                      f"pooled={r['pooled_rho']:+.4f}  cfg={cfg}  {time.time() - t0:.0f}s", flush=True)
    if not report_only:
        np.savez(C.PKG_DIR / "outputs" / "exp_features_targets.npz", **{k.replace("/", "_"): v for k, v in store.items()})

    # ---- 报告：逐折相对基线 ---------------------------------------------------------
    L = ["# 特征 / 目标对照实验（5 折 OOF，原始预测 vs 原始 Target 的 Pearson ρ）", "",
         "基线 = v1 特征 + 1step 目标。「逐折更优」= 5 折中该变体 ρ 高于基线的折数。", "", format_results(results), "",
         "## 相对基线（同模型）", "", "| 变体 | ΔMean | ΔMean−Std | ΔPooled | 逐折更优 |", "|---|---|---|---|---|"]
    base = {m: next(r for r in results if r["name"] == f"{m}/v1/1step") for m in ("ridge", "lgb")}
    for r in results:
        m = r["name"].split("/")[0]
        b = base[m]
        if r is b:
            continue
        wins = sum(x > y for x, y in zip(r["fold_rho"], b["fold_rho"]))
        L.append(f"| {r['name']} | {r['mean'] - b['mean']:+.4f} | {r['mean_minus_std'] - b['mean_minus_std']:+.4f} | "
                 f"{r['pooled_rho'] - b['pooled_rho']:+.4f} | {wins}/5 |")
    (C.REPORT_DIR / "cv_features_targets.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-(len(results) + 4):]))


if __name__ == "__main__":
    import sys
    main(report_only="--report-only" in sys.argv)
