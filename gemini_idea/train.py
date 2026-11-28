"""
Module 3 入口：5 折 OOF + 全量重训 → 各模型 OOF / Test 预测
==========================================================

用法::

    python -m gemini_idea.train                     # 全部模型
    python -m gemini_idea.train --models lgb,ridge  # 指定模型

每个模型、每一折的流程（全部在训练折内部完成，验证块只用于打分）::

    |──── fit (tr_inner) ────|─96─|── inner holdout 90d ──|─96─|── val ──|
    └──────────────── refit 用全部训练折 ───────────────┘

另外记录每折训练期最后 30 天（ref 段）的预测：Module 4 用它来估计预测值的
均值 / 标准差，做标准化和 ±3σ 截断。ref 段在验证块之前，只用过去的信息。

Phase 2 改动
------------
- LGB / CatBoost / Ridge 使用指数时间衰减样本权重 w = exp(−ln2·Δd/half_life)，
  Δd 为样本距本次训练集截止时间的天数；half_life ∈ {270, 365} 天与轮数 / α
  一起在 inner holdout 上选择（见 models.time_decay_weights）。
- 新增近 1 年滑动窗口专精模型 ``lgb_recent`` / ``ridge_recent``：每次训练只用
  训练集最后 35,040 根（≈365 天），作为独立模型进入 Module 4 融合。

输出: outputs/gemini/preds_<model>.pkl、outputs/gemini/models/<model>.pkl、
      results/gemini/model_scores.md
"""
from __future__ import annotations

from gemini_idea.config import BARS_PER_DAY, EMBARGO_BARS, OUT_DIR, REPORT_DIR, SEED, set_global_seed  # noqa: I001

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, results_to_markdown
from gemini_idea.models import (SIGMA_COL, CatModel, LGBModel, LGBRecentModel, NNModel, RidgeModel,
                                RidgeRecentModel)

TRAIN_START = "2017-01-01"
INNER_HOLDOUT = 90 * BARS_PER_DAY
REF_BARS = 30 * BARS_PER_DAY
MODEL_CLASSES = {"lgb": LGBModel, "cat": CatModel, "ridge": RidgeModel, "nn": NNModel,
                 "lgb_recent": LGBRecentModel, "ridge_recent": RidgeRecentModel}


def load_frames():
    full = pd.read_parquet(OUT_DIR / "features.parquet")
    feature_cols = [c for c in full.columns if c.startswith(("z_", "cal_"))]
    sub = full[full["Timestamp"] >= TRAIN_START].reset_index(drop=True)
    train_df = sub[~sub["is_test"]].reset_index(drop=True)
    test_df = sub[sub["is_test"]].reset_index(drop=True)
    return full, train_df, test_df, feature_cols


def inner_split(tr_idx: np.ndarray):
    """训练折内部：最后 90 天作 holdout，前面再隔 embargo。"""
    ho = tr_idx[-INNER_HOLDOUT:]
    fit = tr_idx[: -(INNER_HOLDOUT + EMBARGO_BARS)]
    assert fit.max() + EMBARGO_BARS < ho.min()
    return fit, ho


def make_model(name, cols, full):
    cls = MODEL_CLASSES[name]
    return cls(cols, full) if name == "nn" else cls(cols)


def run_model(name, full, train_df, test_df, cols, splitter):
    t0 = time.time()
    folds = list(splitter.split(len(train_df)))
    oof = np.full(len(train_df), np.nan)
    ref, sel = {}, {}
    for k, (tr, va) in enumerate(folds):
        fit_idx, ho_idx = inner_split(tr)
        m = make_model(name, cols, full)
        scores = m.fit(train_df.iloc[fit_idx], train_df.iloc[ho_idx])
        m.refit(train_df.iloc[tr])
        oof[va] = m.predict(train_df.iloc[va])
        ref_idx = tr[-REF_BARS:]
        ref[k] = (ref_idx, m.predict(train_df.iloc[ref_idx]))
        best = max(scores, key=scores.get)
        sel[k] = dict(choice=best, holdout_rho=scores[best])
        print(f"  [{name}] fold {k}: 选择 {best}（holdout ρ={scores[best]:+.4f}），"
              f"用时 {time.time() - t0:.0f}s")

    # 全量训练（2017 → test 起点前），同样的 inner holdout 选择
    all_idx = np.arange(len(train_df))
    fit_idx, ho_idx = inner_split(all_idx)
    m = make_model(name, cols, full)
    scores = m.fit(train_df.iloc[fit_idx], train_df.iloc[ho_idx])
    m.refit(train_df)
    test_pred = m.predict(test_df)
    ref_idx = all_idx[-REF_BARS:]
    ref["final"] = (ref_idx, m.predict(train_df.iloc[ref_idx]))
    best = max(scores, key=scores.get)
    sel["final"] = dict(choice=best, holdout_rho=scores[best])
    print(f"  [{name}] final: 选择 {best}（holdout ρ={scores[best]:+.4f}），总用时 {time.time() - t0:.0f}s")

    out = dict(name=name, oof=oof, test=test_pred, ref=ref, selection=sel,
               folds=[(tr, va) for tr, va in folds])
    joblib.dump(out, OUT_DIR / f"preds_{name}.pkl")
    (OUT_DIR / "models").mkdir(exist_ok=True)
    state = dict(name=name, feature_cols=cols, state=m.state())
    if hasattr(m, "importance"):
        state["importance"] = m.importance()
    joblib.dump(state, OUT_DIR / "models" / f"{name}.pkl")
    return out


def score_table(names, train_df, splitter):
    y = train_df["Target"].to_numpy()
    sig = train_df[SIGMA_COL].to_numpy(dtype="float64")
    folds = list(splitter.split(len(train_df)))
    res = []
    for n in names:
        p = joblib.load(OUT_DIR / f"preds_{n}.pkl")
        res.append(evaluate_oof(y, p["oof"] * sig, folds, f"{n}（×σ）"))
        res.append(evaluate_oof(y, p["oof"], folds, f"{n}（z 空间）"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_CLASSES))
    args = ap.parse_args()
    set_global_seed(SEED)
    full, train_df, test_df, cols = load_frames()
    print(f"训练期 {train_df.Timestamp.iloc[0]} → {train_df.Timestamp.iloc[-1]}（{len(train_df):,} 行），"
          f"特征 {len(cols)}，test {len(test_df)} 行")
    splitter = PurgedEmbargoTimeSeriesSplit()
    names = [n for n in args.models.split(",") if n]
    for n in names:
        run_model(n, full, train_df, test_df, cols, splitter)

    done = [n for n in MODEL_CLASSES if (OUT_DIR / f"preds_{n}.pkl").exists()]
    res = score_table(done, train_df, splitter)
    md = results_to_markdown(res)
    print(md)
    sel = {n: joblib.load(OUT_DIR / f"preds_{n}.pkl")["selection"] for n in done}
    (REPORT_DIR / "model_scores.md").write_text(
        "# Module 3 · 各单模 OOF Pearson（5 折，2017 起训练）\n\n" + md + "\n\n"
        "## 各折 inner holdout 选出的超参（(half_life, 轮数) / (half_life, α) / epoch）\n\n```json\n"
        + json.dumps(sel, ensure_ascii=False, indent=1, default=float) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
