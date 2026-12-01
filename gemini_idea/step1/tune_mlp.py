"""
MLP 调参 (tune_mlp.py)：结构 × dropout × 损失（MSE / 相关性）的小网格。
防过拟合协议：只在 F0–F2 三折上评估并选型（单种子 42），F3–F4 完全不参与选择，留作确认。
用法：python tune_mlp.py   → reports/mlp_tuning.md、outputs/mlp_tuning.json
"""
from __future__ import annotations

import json
import time

import numpy as np

import config as C
import models as M
from cv import PurgedEmbargoTimeSeriesSplit, pearson
from mlp_np import MLPNP
from train import TRAIN_START, load_matrix

GRID = [  # name: (hidden, dropout, loss)
    ("A 128-64 d0.0 mse（基线）", (128, 64), 0.0, "mse"),
    ("B 128-64 d0.3 mse", (128, 64), 0.3, "mse"),
    ("C 128-64 d0.0 corr", (128, 64), 0.0, "corr"),
    ("D 128-64 d0.3 corr", (128, 64), 0.3, "corr"),
    ("E 128-64 d0.5 corr", (128, 64), 0.5, "corr"),
    ("F 256-128 d0.3 corr", (256, 128), 0.3, "corr"),
    ("G 256-128 d0.5 corr", (256, 128), 0.5, "corr"),
    ("H 64-32 d0.2 corr", (64, 32), 0.2, "corr"),
    ("I 256-128-64 d0.3 corr", (256, 128, 64), 0.3, "corr"),
    ("J 256-128 d0.3 mse", (256, 128), 0.3, "mse"),
    ("K 128-64 d0.3 corr+mse", (128, 64), 0.3, "corr_mse"),
    ("L 64-32 d0.3 mse", (64, 32), 0.3, "mse"),
]
TUNE_FOLDS = [0, 1, 2]


def main():
    train, _, full, i0, feats = load_matrix()
    cols = M.feature_sets(list(feats.columns))["all"]
    X = feats[cols].to_numpy(float)
    sigma = feats["causal_sigma"].to_numpy()
    y_raw = train[C.TARGET_COL].to_numpy()
    y = np.clip(y_raw / sigma[:i0], -5, 5)
    use = full.index[:i0] >= TRAIN_START
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    out = []
    for name, hidden, drop, loss in GRID:
        t0, rhos, eps = time.time(), [], []
        for k in TUNE_FOLDS:
            tr, va = folds[k]
            tr = tr[use[tr]]
            m = MLPNP(seeds=[42], hidden=hidden, dropout=drop, loss=loss).fit(X[tr], y[tr])
            rhos.append(pearson(y_raw[va], m.predict(X[va])))
            eps.append(m.best_iters[0])
        r = np.array(rhos)
        out.append(dict(name=name, hidden=list(hidden), dropout=drop, loss=loss, rho=rhos, epochs=eps,
                        mean=float(r.mean()), mean_minus_std=float(r.mean() - r.std()), secs=time.time() - t0))
        print(f"{name:28s} F0–F2 ρ={np.round(r, 4)}  mean={r.mean():+.4f}  mean−std={r.mean() - r.std():+.4f}  "
              f"epochs={eps}  {time.time() - t0:.0f}s", flush=True)
        (C.PKG_DIR / "outputs" / "mlp_tuning.json").write_text(json.dumps(out, indent=1))
    best = max(out, key=lambda d: (d["mean"], d["mean_minus_std"]))
    L = ["# MLP 调参（仅 F0–F2，单种子 42；F3–F4 不参与选择）", "",
         "| 配置 | F0 | F1 | F2 | Mean | Mean−Std | 各折最佳 epoch |", "|---|---|---|---|---|---|---|"]
    for d in sorted(out, key=lambda d: -d["mean"]):
        L.append(f"| {d['name']} | " + " | ".join(f"{v:+.4f}" for v in d["rho"]) +
                 f" | {d['mean']:+.4f} | {d['mean_minus_std']:+.4f} | {d['epochs']} |")
    L += ["", f"选中：**{best['name']}**（F0–F2 Mean 最高）"]
    (C.REPORT_DIR / "mlp_tuning.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n选中：", best["name"])


if __name__ == "__main__":
    main()
