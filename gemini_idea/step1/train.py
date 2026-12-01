"""
Step 3 / 训练 (train.py)
========================
对每个模型：5 个 purged+embargoed 折各训练一次得到 OOF（验证窗预测），再用全部训练期数据训练一次预测 test。
- 只用 2017-01-01 之后的行训练；目标 = clip(Target / causal_sigma, ±clip)。
- 特征来自 Step 2 的 build_features（只用 ≤ t 行信息）；test 只提供 OHLCV 来计算因果特征，
  本脚本不读取 test 的 Close 做任何收益计算或评分。
- 每个模型结果写入 outputs/pred_<name>.npz（已存在则跳过，--force 重跑），可断点续训。

用法：python train.py [--models lgb,cat,ridge,regime_ridge] [--quick] [--force]
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

import config as C
import features as FE
import models as M
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results
from data import concat_train_test, load_test, load_train

TRAIN_START = pd.Timestamp("2017-01-01")
OUT_DIR = C.PKG_DIR / "outputs"


def load_matrix():
    train, test = load_train(), load_test()
    full, i0 = concat_train_test(train, test)
    feats = FE.build_features(full)
    return train, test, full, i0, feats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb,cat,ridge,regime_ridge")
    ap.add_argument("--quick", action="store_true", help="冒烟测试：树模型只跑很少轮数，结果写到 outputs_quick/")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out_dir = C.PKG_DIR / ("outputs_quick" if args.quick else "outputs")
    out_dir.mkdir(exist_ok=True)

    train, test, full, i0, feats = load_matrix()
    fsets = M.feature_sets(list(feats.columns))
    print({k: len(v) for k, v in fsets.items()}, "（特征集大小）")
    sigma = feats["causal_sigma"].to_numpy()
    y_raw = train[C.TARGET_COL].to_numpy()
    use = (full.index[:i0] >= TRAIN_START)                     # 2017 之后的高流动性行
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    print(f"训练行数（2017+）：{int(use.sum()):,} / {i0:,}；折数 {len(folds)}")

    specs = M.make_specs(args.quick)
    for name in args.models.split(","):
        path = out_dir / f"pred_{name}.npz"
        if path.exists() and not args.force:
            print(f"[{name}] 已存在，跳过（--force 重跑）")
            continue
        spec = specs[name]
        cols = fsets[spec.feature_set]
        X = feats[cols].to_numpy(float)
        y = np.clip(y_raw / sigma[:i0], -spec.clip, spec.clip)
        oof = np.full(i0, np.nan)
        info = []
        t0 = time.time()
        for k, (tr, va) in enumerate(folds):
            tr = tr[use[tr]]
            m = spec.factory().fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
            info.append(getattr(m, "best_iters", None) or getattr(m, "alpha_", None))
            print(f"[{name}] F{k} 完成  train={len(tr):,}  配置={info[-1]}  {time.time() - t0:.0f}s", flush=True)
        # 全量拟合 → test 预测
        tr_all = np.flatnonzero(use)
        final = spec.factory().fit(X[tr_all], y[tr_all])
        test_pred = final.predict(feats[cols].to_numpy(float)[i0:])
        res = evaluate_oof(y_raw, oof, folds, name)            # 原始预测直接对 raw Target 的 ρ
        print(format_results(res))
        np.savez(path, oof=oof, test=test_pred, cols=np.array(cols), info=np.array(str(info)))
        with open(out_dir / f"final_{name}.pkl", "wb") as f:
            pickle.dump(dict(spec_name=name, features=cols, clip=spec.clip, model=final), f)
        print(f"[{name}] 全量模型配置={getattr(final, 'best_iters', None) or final.alpha_}  "
              f"总耗时 {time.time() - t0:.0f}s\n", flush=True)


if __name__ == "__main__":
    main()
