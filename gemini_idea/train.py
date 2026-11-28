"""
Module 3 入口：5 折 OOF + 全量重训 + 多种子平均 + CV-Bagging
===========================================================

用法::

    python -m gemini_idea.train                                   # 底座全部模型 → outputs/gemini/runs/base
    python -m gemini_idea.train --models xgb                      # 只训练 XGBoost
    python -m gemini_idea.train --models lgb,cat,xgb --gbdt-feats base+new --run newfeat   # Row C

每个模型、每一折的流程（全部在训练折内部完成，验证块只用于打分）::

    |──── fit (tr_inner) ────|─96─|── inner holdout 90d ──|─96─|── val ──|
    └──────────────── refit 用全部训练折 ───────────────┘

**多种子平均**：lgb / cat / nn / xgb 对 ``SEEDS[name]`` 中每个种子各训练一次（各自在
inner holdout 上选轮数 / epoch），原始预测取平均。Ridge 是确定性的，只训练一次。

**CV-Bagging**：
- 测试集：5 个折内模型（F0..F4）与全量 final 模型，各自用自己 ref 段（训练期最后 30 天）
  的预测均值 / 标准差标准化后，6 个取等权平均 → ``test_bag``。
- 验证集（用于评估 CV-Bagging 本身）：验证块 k 用折内模型 F0..Fk 的标准化预测等权平均
  → ``oof_bag``。这些模型都只用验证块 k 之前的数据训练，与"测试集用 F0..F4 + final"
  的处境一致，因此 walk-forward 消融能直接衡量 CV-Bagging 的效果。

特征路由见 models.py 文档。输出（目录 = outputs/gemini/runs/<run>/）:
  preds_<model>.pkl：oof / test / ref（单模型），oof_bag / test_bag / ref_bag（CV-Bagging），
                     oof_seeds（每个种子的单模型 OOF，用于复现性检查）
  models/<model>.pkl：每个种子的 final 与 F0..F4 模型
"""
from __future__ import annotations

from gemini_idea.config import BARS_PER_DAY, EMBARGO_BARS, OUT_DIR, REPORT_DIR, SEED, set_global_seed  # noqa: I001

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, results_to_markdown
from gemini_idea.models import (SIGMA_COL, CatModel, LGBModel, NNModel, RegimeRidgeModel, RidgeModel, XGBModel,
                                base_cols, base_plus_new_cols, ridge_cols)

TRAIN_START = "2017-01-01"
INNER_HOLDOUT = 90 * BARS_PER_DAY
REF_BARS = 30 * BARS_PER_DAY
RUNS_DIR = OUT_DIR / "runs"
MODEL_CLASSES = {"lgb": LGBModel, "cat": CatModel, "ridge": RidgeModel, "nn": NNModel,
                 "regime_ridge": RegimeRidgeModel, "xgb": XGBModel}
MULTI_SEEDS = [SEED, 1024, 2025]
SEEDS = {"lgb": MULTI_SEEDS, "cat": MULTI_SEEDS, "nn": MULTI_SEEDS, "xgb": [SEED],
         "ridge": [SEED], "regime_ridge": [SEED]}


def load_frames():
    full = pd.read_parquet(OUT_DIR / "features.parquet")
    feature_cols = [c for c in full.columns if c.startswith(("z_", "cal_"))]
    sub = full[full["Timestamp"] >= TRAIN_START].reset_index(drop=True)
    train_df = sub[~sub["is_test"]].reset_index(drop=True)
    test_df = sub[sub["is_test"]].reset_index(drop=True)
    return full, train_df, test_df, feature_cols


def route_cols(name: str, cols: list[str], gbdt_feats: str = "base") -> list[str]:
    """特征路由：lgb/cat/xgb/nn → 72 基础（Row C 时 lgb/cat/xgb 可加 12 个新因子），
    ridge → 77，regime_ridge → 由模型自身固定 12 个。"""
    if name in ("lgb", "cat", "xgb"):
        return base_plus_new_cols(cols) if gbdt_feats == "base+new" else base_cols(cols)
    if name == "nn":
        return base_cols(cols)
    if name == "ridge":
        return ridge_cols(cols)
    return cols


def inner_split(tr_idx: np.ndarray):
    """训练折内部：最后 90 天作 holdout，前面再隔 embargo。"""
    ho = tr_idx[-INNER_HOLDOUT:]
    fit = tr_idx[: -(INNER_HOLDOUT + EMBARGO_BARS)]
    assert fit.max() + EMBARGO_BARS < ho.min()
    return fit, ho


def make_model(name, cols, full, seed):
    cls = MODEL_CLASSES[name]
    return cls(cols, full, seed) if name == "nn" else cls(cols, seed)


def _zs(pred, ref_pred):
    return (pred - ref_pred.mean()) / ref_pred.std()


def run_model(name, full, train_df, test_df, cols, splitter, out_dir: Path, gbdt_feats="base"):
    t0 = time.time()
    use_cols = route_cols(name, cols, gbdt_feats)
    seeds = SEEDS[name]
    folds = list(splitter.split(len(train_df)))
    K, n = len(folds), len(train_df)
    blocks = [train_df.iloc[va] for _, va in folds]

    oof = np.full(n, np.nan)
    oof_seeds = {s: np.full(n, np.nan) for s in seeds}
    ref, sel, states = {}, {}, {}
    later = {}           # later[j][k]：折内模型 j 对验证块 k（k ≥ j）的种子平均预测
    test_members = {}    # 每个成员（F0..F4, final）对 test 的种子平均预测
    importances = []

    def train_member(fit_idx, ho_idx, full_idx, label):
        ms = []
        for s in seeds:
            m = make_model(name, use_cols, full, s)
            scores = m.fit(train_df.iloc[fit_idx], train_df.iloc[ho_idx])
            m.refit(train_df.iloc[full_idx])
            best = max(scores, key=scores.get)
            sel.setdefault(label, {})[s] = dict(choice=best, holdout_rho=scores[best])
            ms.append(m)
        states[label] = [m.state() for m in ms]
        return ms

    def avg_pred(ms, frame):
        return np.mean([m.predict(frame) for m in ms], axis=0)

    for j, (tr, va) in enumerate(folds):
        fit_idx, ho_idx = inner_split(tr)
        ms = train_member(fit_idx, ho_idx, tr, j)
        for s, m in zip(seeds, ms):
            oof_seeds[s][va] = m.predict(blocks[j])
        later[j] = {k: avg_pred(ms, blocks[k]) for k in range(j, K)}
        oof[va] = later[j][j]
        ref_idx = tr[-REF_BARS:]
        ref[j] = (ref_idx, avg_pred(ms, train_df.iloc[ref_idx]))
        test_members[j] = avg_pred(ms, test_df)
        print(f"  [{name}] fold {j}: " + ", ".join(f"seed {s}→{v['choice']}（{v['holdout_rho']:+.4f}）"
                                                 for s, v in sel[j].items()) + f"，用时 {time.time() - t0:.0f}s")

    all_idx = np.arange(n)
    fit_idx, ho_idx = inner_split(all_idx)
    ms = train_member(fit_idx, ho_idx, all_idx, "final")
    test_pred = avg_pred(ms, test_df)
    ref_idx = all_idx[-REF_BARS:]
    ref["final"] = (ref_idx, avg_pred(ms, train_df.iloc[ref_idx]))
    test_members["final"] = test_pred
    if hasattr(ms[0], "importance"):
        importances = [m.importance() for m in ms]
    print(f"  [{name}] final: " + ", ".join(f"seed {s}→{v['choice']}" for s, v in sel["final"].items())
          + f"，总用时 {time.time() - t0:.0f}s")

    # ---- CV-Bagging（成员各自用自己 ref 段的统计量标准化后等权平均）----
    oof_bag = np.full(n, np.nan)
    for k, (_, va) in enumerate(folds):
        oof_bag[va] = np.mean([_zs(later[j][k], ref[j][1]) for j in range(k + 1)], axis=0)
    test_bag = np.mean([_zs(test_members[u], ref[u][1]) for u in list(range(K)) + ["final"]], axis=0)
    ref_bag = {u: (idx, _zs(p, p)) for u, (idx, p) in ref.items()}

    out = dict(name=name, cols=use_cols, seeds=seeds, oof=oof, test=test_pred, ref=ref,
               oof_bag=oof_bag, test_bag=test_bag, ref_bag=ref_bag, oof_seeds=oof_seeds,
               selection=sel, folds=[(tr, va) for tr, va in folds])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    joblib.dump(out, out_dir / f"preds_{name}.pkl")
    state = dict(name=name, feature_cols=use_cols, seeds=seeds, members=states)
    if importances:
        state["importance"] = pd.concat(importances, axis=1).mean(axis=1)
    joblib.dump(state, out_dir / "models" / f"{name}.pkl", compress=3)
    return out


def score_table(names, train_df, splitter, src: Path, bag: bool = False):
    y = train_df["Target"].to_numpy()
    sig = train_df[SIGMA_COL].to_numpy(dtype="float64")
    folds = list(splitter.split(len(train_df)))
    key = "oof_bag" if bag else "oof"
    res = []
    for n in names:
        p = joblib.load(src / f"preds_{n}.pkl")
        res.append(evaluate_oof(y, p[key] * sig, folds, f"{n}（×σ{'，CV-Bagging' if bag else ''}）"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb,cat,ridge,nn,regime_ridge,xgb")
    ap.add_argument("--gbdt-feats", default="base", choices=["base", "base+new"])
    ap.add_argument("--run", default="base", help="输出子目录 outputs/gemini/runs/<run>")
    args = ap.parse_args()
    set_global_seed(SEED)
    out_dir = RUNS_DIR / args.run
    full, train_df, test_df, cols = load_frames()
    print(f"训练期 {train_df.Timestamp.iloc[0]} → {train_df.Timestamp.iloc[-1]}（{len(train_df):,} 行），"
          f"候选特征 {len(cols)}，test {len(test_df)} 行，输出 {out_dir}")
    splitter = PurgedEmbargoTimeSeriesSplit()
    for n in [n for n in args.models.split(",") if n]:
        run_model(n, full, train_df, test_df, cols, splitter, out_dir, args.gbdt_feats)

    done = [n for n in MODEL_CLASSES if (out_dir / f"preds_{n}.pkl").exists()]
    res = score_table(done, train_df, splitter, out_dir) + score_table(done, train_df, splitter, out_dir, bag=True)
    md = results_to_markdown(res)
    print(md)
    sel = {n: joblib.load(out_dir / f"preds_{n}.pkl")["selection"] for n in done}
    (REPORT_DIR / f"model_scores_{args.run}.md").write_text(
        f"# 各单模 OOF Pearson（run = {args.run}，5 折，2017 起训练）\n\n" + md + "\n\n"
        "## 各折 / 各种子 inner holdout 选出的超参（轮数 / α / epoch）\n\n```json\n"
        + json.dumps(sel, ensure_ascii=False, indent=1, default=float) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
