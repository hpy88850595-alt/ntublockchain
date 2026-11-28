"""
Module 3 入口：最终方案 Row P 的 5 个模型 —— 5 折 OOF + 全量重训
==================================================================

用法::

    python -m gemini_idea.train                     # 全部 5 个模型（4 核约 30 分钟）
    python -m gemini_idea.train --models lgb,ridge  # 指定模型

模型与特征路由（SEED = 42，见 models.py）::

    lgb / cat / nn   第一版 72 个特征，标签 clip(Target/σ, ±8)
    ridge            72 + 5 个体制交互 = 77 个特征，标签 ±5
    regime_ridge     12 个体制 / 微观结构特征，标签 ±5

每个模型、每一折的流程（全部在训练折内部完成，验证块只用于打分）::

    |──── fit (tr_inner) ────|─96─|── inner holdout 90d ──|─96─|── val ──|
    └──────────────── refit 用全部训练折 ───────────────┘

另外记录每折训练期最后 30 天（ref 段）的预测：Module 4 用它来估计预测值的
均值 / 标准差，做标准化和 ±3σ 截断。ref 段在验证块之前，只用过去的信息。

输出: outputs/gemini/preds_<model>.pkl、outputs/gemini/models/<model>.pkl、
      results/gemini/model_scores.md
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
from gemini_idea.models import SIGMA_COL, CatModel, LGBModel, NNModel, RegimeRidgeModel, RidgeModel, base_cols

TRAIN_START = "2017-01-01"
INNER_HOLDOUT = 90 * BARS_PER_DAY
REF_BARS = 30 * BARS_PER_DAY
# 顺序即融合时的模型顺序（影响 SLSQP 的数值路径，勿改）
MODEL_CLASSES = {"lgb": LGBModel, "cat": CatModel, "ridge": RidgeModel, "nn": NNModel,
                 "regime_ridge": RegimeRidgeModel}


def load_frames():
    full = pd.read_parquet(OUT_DIR / "features.parquet")
    feature_cols = [c for c in full.columns if c.startswith(("z_", "cal_"))]
    sub = full[full["Timestamp"] >= TRAIN_START].reset_index(drop=True)
    train_df = sub[~sub["is_test"]].reset_index(drop=True)
    test_df = sub[sub["is_test"]].reset_index(drop=True)
    return full, train_df, test_df, feature_cols


def route_cols(name: str, cols: list[str]) -> list[str]:
    """特征路由：lgb / cat / nn → 72 个基础特征；ridge → 全部 77 个；regime_ridge 由模型固定 12 个。"""
    return base_cols(cols) if name in ("lgb", "cat", "nn") else cols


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
    use_cols = route_cols(name, cols)
    folds = list(splitter.split(len(train_df)))
    oof = np.full(len(train_df), np.nan)
    ref, sel = {}, {}
    for k, (tr, va) in enumerate(folds):
        fit_idx, ho_idx = inner_split(tr)
        m = make_model(name, use_cols, full)
        scores = m.fit(train_df.iloc[fit_idx], train_df.iloc[ho_idx])
        m.refit(train_df.iloc[tr])
        oof[va] = m.predict(train_df.iloc[va])
        ref_idx = tr[-REF_BARS:]
        ref[k] = (ref_idx, m.predict(train_df.iloc[ref_idx]))
        best = max(scores, key=scores.get)
        sel[k] = dict(choice=best, holdout_rho=scores[best])
        print(f"  [{name}] fold {k}: 选择 {best}（holdout ρ={scores[best]:+.4f}），用时 {time.time() - t0:.0f}s")

    # 全量训练（2017 → test 起点前），同样的 inner holdout 选择
    all_idx = np.arange(len(train_df))
    fit_idx, ho_idx = inner_split(all_idx)
    m = make_model(name, use_cols, full)
    scores = m.fit(train_df.iloc[fit_idx], train_df.iloc[ho_idx])
    m.refit(train_df)
    test_pred = m.predict(test_df)
    ref_idx = all_idx[-REF_BARS:]
    ref["final"] = (ref_idx, m.predict(train_df.iloc[ref_idx]))
    best = max(scores, key=scores.get)
    sel["final"] = dict(choice=best, holdout_rho=scores[best])
    print(f"  [{name}] final: 选择 {best}（holdout ρ={scores[best]:+.4f}），总用时 {time.time() - t0:.0f}s")

    out = dict(name=name, cols=getattr(m, "cols", use_cols), oof=oof, test=test_pred, ref=ref,
               selection=sel, folds=[(tr, va) for tr, va in folds])
    joblib.dump(out, OUT_DIR / f"preds_{name}.pkl")
    (OUT_DIR / "models").mkdir(parents=True, exist_ok=True)
    state = dict(name=name, feature_cols=getattr(m, "cols", use_cols), state=m.state())
    if hasattr(m, "importance"):
        state["importance"] = m.importance()
    joblib.dump(state, OUT_DIR / "models" / f"{name}.pkl")
    return out


def score_table(names, train_df, splitter, src: Path = OUT_DIR):
    y = train_df["Target"].to_numpy()
    sig = train_df[SIGMA_COL].to_numpy(dtype="float64")
    folds = list(splitter.split(len(train_df)))
    res = []
    for n in names:
        p = joblib.load(src / f"preds_{n}.pkl")
        res.append(evaluate_oof(y, p["oof"] * sig, folds, f"{n}（×σ）"))
    return res


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_CLASSES))
    args = ap.parse_args(argv)
    set_global_seed(SEED)
    full, train_df, test_df, cols = load_frames()
    print(f"训练期 {train_df.Timestamp.iloc[0]} → {train_df.Timestamp.iloc[-1]}（{len(train_df):,} 行），"
          f"特征 {len(cols)}，test {len(test_df)} 行")
    splitter = PurgedEmbargoTimeSeriesSplit()
    for n in [n for n in args.models.split(",") if n]:
        run_model(n, full, train_df, test_df, cols, splitter)

    done = [n for n in MODEL_CLASSES if (OUT_DIR / f"preds_{n}.pkl").exists()]
    md = results_to_markdown(score_table(done, train_df, splitter))
    print(md)
    sel = {n: joblib.load(OUT_DIR / f"preds_{n}.pkl")["selection"] for n in done}
    (REPORT_DIR / "model_scores.md").write_text(
        "# Module 3 · 各单模 OOF Pearson（最终方案 Row P，5 折，2017 起训练，SEED = 42）\n\n" + md + "\n\n"
        "## 各折 inner holdout 选出的超参（轮数 / α / epoch）\n\n```json\n"
        + json.dumps(sel, ensure_ascii=False, indent=1, default=float) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
