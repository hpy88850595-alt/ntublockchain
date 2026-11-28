"""
Module 4 + 5：集成融合、后处理与交付物 (Ensemble, post-processing, deliverables)
================================================================================

用法::

    python -m gemini_idea.ensemble

整个流程以"部署单元"为单位：每个 CV 验证块是一个单元，test 是最后一个单元。
每个单元只能使用它之前的信息，与真实提交时的处境完全一致。

1. **标准化（Z-Score）**：模型 m 在单元 u 上的预测减去均值、除以标准差。
   均值和标准差来自该单元训练期**最后 30 天（ref 段）**的预测，而不是验证块 / test
   自身的预测：用 test 全部 2,881 个预测的统计量，等于让 t 时刻的输出依赖 t 之后的特征。
2. **融合权重（Phase 1 改造）**：SLSQP 最大化风险调整目标

       J(w) = mean(ρ_fold) − 0.75 · std(ρ_fold) − 0.05 · Σ (w − w_prior)²

   ρ_fold 是各验证块各自的 Pearson（不再用跨折拼接的 ρ，后者会被高波动折主导）。
   约束：非负、和为 1，且**每个模型家族的权重之和**落在 ``FAMILY_BOUNDS`` 内
   （cat 0.20–0.45、lgb 0.20–0.40、ridge 0.10–0.30、regime_ridge 0.10–0.30、
   nn 0.00–0.12）。
   w_prior = 各家族区间中点按和为 1 归一化，家族内等分。
   同时做 **walk-forward** 检验：第 k 折的选择只用第 0..k−1 折。
3. **σ 缩放**：模型预测的是 Target/σ。最终输出 = 融合 z × σ_eff^p，其中
   σ_eff = min(σ, c × 过去 30 天 σ 中位数)（因果）。**p 只允许 {0, 0.3, 0.5, 0.7, 1.0}**
   （Phase 1：p ≥ 2 时高波动期的预测被放大十几倍，跨波动率体制拼接后整体 ρ 崩溃）。
   (p, c) 和权重一起按 J 选择。
4. **±3σ 截断**：用 ref 段最终输出的均值 ± 3 × 标准差作为截断阈值（同样只用过去）。
5. **交付**：submission.csv（严格校验）、model.pkl、汇总表、Top-20 特征重要性图。
"""
from __future__ import annotations

from gemini_idea.config import (OUT_DIR, REPORT_DIR, ROOT, SAMPLE_SUB, SEED, TEST_ROWS,  # noqa: I001
                                set_global_seed)

import argparse
import itertools
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, pearson, results_to_markdown
from gemini_idea.features import Z_WINDOW
from gemini_idea.models import SIGMA_COL
from gemini_idea.train import MODEL_CLASSES, RUNS_DIR, load_frames, score_table

P_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]
assert max(P_GRID) < 2, "Phase 1 红线：禁止 σ 幂次 p ≥ 2"
CAP_GRID = [None, 3.0, 2.0]

# Phase 1：多家族权重约束与先验
# regime_ridge（低维交互专家）单独成一个家族
FAMILY = {"cat": "cat", "lgb": "lgb", "ridge": "ridge", "nn": "nn", "regime_ridge": "regime", "xgb": "xgb"}
# v5：放宽线性模型的权重上限，让跨折稳定的 ridge / regime_ridge 在更早折支持时拿到更多权重
FAMILY_BOUNDS = {"cat": (0.20, 0.45), "lgb": (0.20, 0.40), "ridge": (0.10, 0.30), "nn": (0.00, 0.12),
                 "regime": (0.10, 0.30)}
# 加入 XGBoost 后：xgb 0.10–0.30，cat / lgb 相应下调
FAMILY_BOUNDS_XGB = {**FAMILY_BOUNDS, "cat": (0.15, 0.40), "lgb": (0.15, 0.35), "xgb": (0.10, 0.30)}


def family_bounds(names) -> dict:
    return FAMILY_BOUNDS_XGB if "xgb" in names else FAMILY_BOUNDS


# 消融各行 / 最终提交的模型来源（outputs/gemini/<目录>/preds_<model>.pkl）
ROW_SOURCES = {
    # P：当前 CV 最优（walk-forward 均值−标准差 +0.0178），单种子、不用 CV-Bagging：
    #    第一版 LGB / Cat / NN（v1/）+ v4 Ridge 与 12 特征 regime_ridge（best/，与 v4 逐位一致）
    "P": {"lgb": "v1", "cat": "v1", "nn": "v1", "ridge": "best", "regime_ridge": "best"},
    "A": {n: "runs/base" for n in ["lgb", "cat", "ridge", "nn", "regime_ridge"]},
    "B": {n: "runs/base" for n in ["lgb", "cat", "ridge", "nn", "regime_ridge", "xgb"]},
    "C": {"lgb": "runs/newfeat", "cat": "runs/newfeat", "xgb": "runs/newfeat", "ridge": "runs/base",
          "nn": "runs/base", "regime_ridge": "runs/base"},
}


def stage(sources: dict[str, str], dst: Path) -> Path:
    """把各模型（可来自不同 run）的预测与模型文件复制到 dst，供 Units / main 读取。"""
    (dst / "models").mkdir(parents=True, exist_ok=True)
    for n, run in sources.items():
        src = RUNS_DIR.parent / run
        shutil.copy(src / f"preds_{n}.pkl", dst / f"preds_{n}.pkl")
        if (src / "models" / f"{n}.pkl").exists():
            shutil.copy(src / "models" / f"{n}.pkl", dst / "models" / f"{n}.pkl")
    return dst
RISK_LAMBDA = 0.75         # std(ρ_fold) 的惩罚系数（v5 由 0.5 提高到 0.75）
PRIOR_LAMBDA = 0.05        # 偏离先验权重的 L2 惩罚系数
CLIP_SIGMA = 3.0
SUB_DIR = ROOT / "submissions" / "gemini"
STARTER_BASELINE = -0.03145


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------
def sigma_eff_table(full: pd.DataFrame) -> pd.DataFrame:
    """σ 及其过去 30 天中位数（因果 rolling，含当前行）。按时间戳索引。"""
    s = full.set_index("Timestamp")[SIGMA_COL].astype("float64")
    med = s.rolling(Z_WINDOW, min_periods=Z_WINDOW // 4).median()
    return pd.DataFrame({"sigma": s, "sigma_med": med})


def sigma_eff(sig, med, cap):
    return sig if cap is None else np.minimum(sig, cap * med)


class Units:
    """把各模型的预测整理成 {单元: (z 矩阵, ref z 矩阵, σ, σ_med, ref σ, ref σ_med, y)}。"""

    def __init__(self, names, train_df, test_df, sig_tab, bag: bool = False):
        """bag=True：使用 CV-Bagging 的 oof_bag / test_bag / ref_bag（见 train.py）。"""
        self.names = names
        self.bag = bag
        sfx = "_bag" if bag else ""
        preds = {n: joblib.load(OUT_DIR / f"preds_{n}.pkl") for n in names}
        self.folds = preds[names[0]]["folds"]
        ts_tr = train_df["Timestamp"].values
        y = train_df["Target"].to_numpy()
        self.stats = {}
        self.data = {}
        keys = list(range(len(self.folds))) + ["final"]
        for u in keys:
            if u == "final":
                idx_ts = test_df["Timestamp"].values
                raw = np.column_stack([preds[n]["test" + sfx] for n in names])
                yy = np.full(len(idx_ts), np.nan)
            else:
                va = self.folds[u][1]
                idx_ts = ts_tr[va]
                raw = np.column_stack([preds[n]["oof" + sfx][va] for n in names])
                yy = y[va]
            ref_idx = preds[names[0]]["ref" + sfx][u][0]
            ref_raw = np.column_stack([preds[n]["ref" + sfx][u][1] for n in names])
            mu, sd = ref_raw.mean(0), ref_raw.std(0)
            self.stats[u] = dict(mu=mu, sd=sd)
            st = sig_tab.loc[idx_ts]
            rst = sig_tab.loc[ts_tr[ref_idx]]
            self.data[u] = dict(
                z=(raw - mu) / sd, ref_z=(ref_raw - mu) / sd, y=yy,
                sig=st["sigma"].to_numpy(), med=st["sigma_med"].to_numpy(),
                rsig=rst["sigma"].to_numpy(), rmed=rst["sigma_med"].to_numpy(),
                ts=idx_ts,
            )

    def fold_keys(self):
        return list(range(len(self.folds)))


# ---------------------------------------------------------------------------
# 融合
# ---------------------------------------------------------------------------
def output(d, w, p, cap, ref=False):
    z = (d["ref_z"] if ref else d["z"]) @ w
    s = sigma_eff(d["rsig"], d["rmed"], cap) if ref else sigma_eff(d["sig"], d["med"], cap)
    return z * s ** p


def pooled_rho(U, keys, w, p, cap):
    """跨折拼接的 ρ（只作诊断报告，不再作为优化目标）。"""
    y = np.concatenate([U.data[k]["y"] for k in keys])
    f = np.concatenate([output(U.data[k], w, p, cap) for k in keys])
    return pearson(y, f)


def fold_rhos(U, keys, fn):
    return np.array([pearson(U.data[k]["y"], fn(k)) for k in keys])


def family_setup(names):
    """返回 (家族 → 模型下标, 先验权重)。先验 = 家族区间中点（归一化），家族内等分。"""
    fams = {}
    for i, n in enumerate(names):
        fams.setdefault(FAMILY[n], []).append(i)
    B = family_bounds(names)
    mid = {f: sum(B[f]) / 2 for f in fams}
    tot = sum(mid.values())
    prior = np.zeros(len(names))
    for f, idx in fams.items():
        prior[idx] = mid[f] / tot / len(idx)
    lo = sum(B[f][0] for f in fams)
    hi = sum(B[f][1] for f in fams)
    assert lo <= 1 <= hi, f"家族权重区间不可行：下限和 {lo:.2f}，上限和 {hi:.2f}"
    return fams, prior


def objective(rhos, w, prior):
    """J = mean(ρ_fold) − RISK_LAMBDA·std(ρ_fold) − 0.05·Σ(w − w_prior)²"""
    return rhos.mean() - RISK_LAMBDA * rhos.std() - PRIOR_LAMBDA * float(((w - prior) ** 2).sum())


def fit_weights(U, keys, p, cap):
    names = U.names
    if len(names) == 1:
        return np.ones(1)
    fams, prior = family_setup(names)
    def neg_j(w):
        w = np.maximum(w, 0)
        return -objective(fold_rhos(U, keys, lambda k: output(U.data[k], w, p, cap)), w, prior)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for f, idx in fams.items():
        lo, hi = family_bounds(names)[f]
        cons.append({"type": "ineq", "fun": lambda w, idx=idx, lo=lo: w[idx].sum() - lo})
        cons.append({"type": "ineq", "fun": lambda w, idx=idx, hi=hi: hi - w[idx].sum()})
    B = family_bounds(names)
    bounds = [(0.0, B[FAMILY[n]][1]) for n in names]
    res = minimize(neg_j, prior.copy(), method="SLSQP", bounds=bounds, constraints=cons,
                   options=dict(maxiter=300, ftol=1e-10))
    w = np.maximum(res.x, 0)
    w = w / w.sum()
    # SLSQP 偶尔停在约束边界外一点点：不可行则退回先验（先验必然可行）
    ok = all(B[f][0] - 1e-6 <= w[idx].sum() <= B[f][1] + 1e-6 for f, idx in fams.items())
    return w if ok else prior


def select(U, keys):
    """在给定的折上按 J 联合选择 (p, cap, 权重)。"""
    _, prior = family_setup(U.names)
    best = None
    for p, cap in itertools.product(P_GRID, CAP_GRID):
        if p == 0 and cap is not None:
            continue
        w = fit_weights(U, keys, p, cap)
        j = objective(fold_rhos(U, keys, lambda k: output(U.data[k], w, p, cap)), w, prior)
        if best is None or j > best["J"]:
            best = dict(p=p, cap=cap, w=w, J=j, pooled=pooled_rho(U, keys, w, p, cap))
    return best


def clip_output(d, w, p, cap, mode="final"):
    """±3σ 截断，阈值来自 ref 段（过去）。

    mode="final"：截断最终输出（融合 z × σ_eff^p）；
    mode="z"    ：先截断融合 z，再乘 σ_eff^p。σ 缩放本来就是为了让高波动时段的
                  预测幅度更大，"final" 模式会把这部分幅度截掉；"z" 模式只截掉
                  模型自身的极端信号。两者在 OOF 上择优（见 select_clip）。
    """
    if mode == "final":
        f, r = output(d, w, p, cap), output(d, w, p, cap, ref=True)
    else:
        f, r = d["z"] @ w, d["ref_z"] @ w
    lo, hi = r.mean() - CLIP_SIGMA * r.std(), r.mean() + CLIP_SIGMA * r.std()
    rate = float(np.mean((f < lo) | (f > hi)))
    f = np.clip(f, lo, hi)
    if mode == "z":
        f = f * sigma_eff(d["sig"], d["med"], cap) ** p
    return f, (float(lo), float(hi)), rate


CLIP_MODES = ["final", "z"]


def select_clip(U, keys, w, p, cap):
    """截断模式同样按 J 选择（权重固定，先验惩罚项相同，只比较 mean − 0.5·std）。"""
    _, prior = family_setup(U.names)
    sc = {m: objective(fold_rhos(U, keys, lambda k: clip_output(U.data[k], w, p, cap, m)[0]), w, prior)
          for m in CLIP_MODES}
    return max(sc, key=sc.get), sc


def oof_vector(U, n_train, fn):
    oof = np.full(n_train, np.nan)
    for k in U.fold_keys():
        oof[U.folds[k][1]] = fn(k)
    return oof


# ---------------------------------------------------------------------------
# 交付物
# ---------------------------------------------------------------------------
def write_submission(ts, pred) -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE_SUB)
    assert len(pred) == TEST_ROWS == len(sample), "行数不是 2,881"
    assert (pd.to_datetime(sample["Timestamp"]).values == ts).all(), "时间戳与 sample_submission 不一致"
    sub = pd.DataFrame({"Timestamp": sample["Timestamp"], "Prediction": pred})
    assert list(sub.columns) == list(sample.columns), "列名与 sample_submission 不一致"
    assert np.isfinite(sub["Prediction"]).all(), "存在 NaN / Inf"
    assert sub["Prediction"].std() > 0, "预测为常数"
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUB_DIR / "submission.csv", index=False)
    back = pd.read_csv(SUB_DIR / "submission.csv")        # 读回再校验一次
    assert back.shape == sample.shape and list(back.columns) == list(sample.columns)
    assert (back["Timestamp"] == sample["Timestamp"]).all() and np.isfinite(back["Prediction"]).all()
    return sub


def importance_plot(names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imps = []
    for n in names:
        st = joblib.load(OUT_DIR / "models" / f"{n}.pkl")
        if "importance" in st:
            s = st["importance"].astype(float)
            imps.append((s / s.sum()).rename(n))
    if not imps:
        return None
    df = pd.concat(imps, axis=1)
    df["mean"] = df.mean(axis=1)
    top = df.sort_values("mean", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    top[[c for c in top.columns if c != "mean"]].iloc[::-1].plot.barh(ax=ax, width=0.8)
    ax.set_xlabel("normalized importance (LightGBM gain / CatBoost PredictionValuesChange)")
    ax.set_title("Top-20 feature importance (final models)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance_top20.png", dpi=150)
    plt.close(fig)
    df.sort_values("mean", ascending=False).to_csv(REPORT_DIR / "feature_importance.csv")
    return top


def main(row: str = "P", bag: bool = False):
    """row：ROW_SOURCES 中的组合；bag：是否使用 CV-Bagging。结果写入 outputs/gemini/final/。"""
    global OUT_DIR
    final_dir = RUNS_DIR.parent / "final"
    shutil.rmtree(final_dir, ignore_errors=True)
    OUT_DIR = stage(ROW_SOURCES[row], final_dir)
    set_global_seed(SEED)
    full, train_df, test_df, cols = load_frames()
    names = [n for n in MODEL_CLASSES if n in ROW_SOURCES[row]]
    print(f"Row {row}（CV-Bagging={bag}），模型:", names)
    U = Units(names, train_df, test_df, sigma_eff_table(full), bag=bag)
    keys = U.fold_keys()
    y = train_df["Target"].to_numpy()
    n = len(train_df)
    folds = U.folds
    rows = []

    # --- 单模（标准化后 ×σ¹，便于和 Module 3 对比） ---
    for i, nm in enumerate(names):
        e = np.eye(len(names))[i]
        rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: output(U.data[k], e, 1, None)), folds,
                                 f"单模 {nm}（标准化 ×σ）"))
    # --- 等权 / 先验权重融合 ---
    eq = np.full(len(names), 1 / len(names))
    rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: output(U.data[k], eq, 1, None)), folds,
                             "等权融合（×σ）"))
    _, prior = family_setup(names)
    rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: output(U.data[k], prior, 1, None)), folds,
                             "先验权重融合（×σ）"))
    # --- 全 OOF 上选择 (p, cap, w) ---
    best = select(U, keys)
    w, p, cap = best["w"], best["p"], best["cap"]
    rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: output(U.data[k], w, 1, None)), folds,
                             "优化权重融合（×σ）"))
    rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: output(U.data[k], w, p, cap)), folds,
                             f"优化权重 + σ_eff^{p}（cap={cap}）"))
    clip_mode, clip_scores = select_clip(U, keys, w, p, cap)
    for mode in CLIP_MODES:
        rows.append(evaluate_oof(y, oof_vector(U, n, lambda k: clip_output(U.data[k], w, p, cap, mode)[0]),
                                 folds, f"+ ±3σ 截断（{mode} 模式）" + ("  ← 最终" if mode == clip_mode else "")))
    clip_rate = [clip_output(U.data[k], w, p, cap, clip_mode)[2] for k in keys]

    # --- walk-forward 不偏检验：第 k 折的选择只用第 0..k−1 折 ---
    wf = np.full(n, np.nan)
    wf_sel = {}
    for k in keys[1:]:
        b = select(U, keys[:k])
        cm, _ = select_clip(U, keys[:k], b["w"], b["p"], b["cap"])
        wf[folds[k][1]] = clip_output(U.data[k], b["w"], b["p"], b["cap"], cm)[0]
        wf_sel[k] = dict(p=b["p"], cap=b["cap"], clip=cm, w=dict(zip(names, np.round(b["w"], 3).tolist())))
    wf_pooled = pearson(y[np.concatenate([va for _, va in folds[1:]])], wf[np.concatenate([va for _, va in folds[1:]])])
    wf_folds = folds[1:]
    wf_res = evaluate_oof(y, wf, wf_folds, "walk-forward 最终（权重只用更早折）", fold_offset=1)

    # --- test 预测 ---
    d = U.data["final"]
    test_pred, (lo, hi), test_clip = clip_output(d, w, p, cap, clip_mode)
    sub = write_submission(d["ts"], test_pred)
    print(f"submission: {sub.shape}，std={sub.Prediction.std():.3e}，test 截断比例 {test_clip:.2%}")

    # --- model.pkl ---
    bundle = dict(
        seed=SEED, feature_cols=cols, train_start="2017-01-01", models_order=names,
        models={nm: joblib.load(OUT_DIR / "models" / f"{nm}.pkl") for nm in names},
        standardize={nm: dict(mu=float(U.stats["final"]["mu"][i]), sd=float(U.stats["final"]["sd"][i]))
                     for i, nm in enumerate(names)},
        blend_weights=dict(zip(names, w.tolist())), sigma_power=p, sigma_cap=cap,
        clip=(lo, hi), clip_mode=clip_mode, sigma_col=SIGMA_COL,
        row=row, cv_bagging=bag, row_sources=ROW_SOURCES[row],
    )
    joblib.dump(bundle, OUT_DIR / "model.pkl", compress=3)
    size_mb = (OUT_DIR / "model.pkl").stat().st_size / 2 ** 20
    if size_mb < 50:
        shutil.copy(OUT_DIR / "model.pkl", SUB_DIR / "model.pkl")
    print(f"model.pkl: {size_mb:.1f} MB")

    # --- 报告 ---
    top = importance_plot(names)
    md_main = results_to_markdown(rows)
    md_wf = results_to_markdown([wf_res])
    print(md_main)
    print(md_wf)
    single_factor = (REPORT_DIR / "feature_report.md").read_text(encoding="utf-8")
    sf = single_factor.split("## 单因子基线（OOF Pearson）")[1].split("##")[0].strip()
    splitter = PurgedEmbargoTimeSeriesSplit()
    m3 = results_to_markdown(score_table(names, train_df, splitter, OUT_DIR)
                             + (score_table(names, train_df, splitter, OUT_DIR, bag=True) if bag else []))
    lines = [
        "# gemini-idea · 实验汇总（Baseline → 特征工程 → 单模 → 融合）", "",
        "所有分数均为 5 折 purged + embargoed 时序 CV 的样本外 Pearson ρ"
        "（验证期 2025-07-23 → 2026-10-16，每折 90 天）。", "",
        f"## 0. Starter Baseline\n\n课程提供的 Starter Baseline：ρ = {STARTER_BASELINE}（官方给出的测试集分数，非本 CV）。", "",
        "## 1. 特征工程：单因子基线", "", sf, "",
        "## 2. 各单模（Module 3，原始输出）", "",
        f"最终组合：Row {row}，CV-Bagging = {bag}；模型来源 {json.dumps(ROW_SOURCES[row])}。", "", m3, "",
        "## 3. 融合与后处理（Module 4）", "", md_main, "",
        f"- 选中的融合权重：{json.dumps(dict(zip(names, np.round(w, 4).tolist())))}",
        f"- 先验权重：{json.dumps(dict(zip(names, np.round(prior, 4).tolist())))}；家族区间：{json.dumps(family_bounds(names))}",
        f"- 目标 J = mean(ρ_fold) − {RISK_LAMBDA}·std(ρ_fold) − {PRIOR_LAMBDA}·Σ(w − w_prior)²；选中 J = {best['J']:+.4f}，"
        f"跨折拼接 ρ = {best['pooled']:+.4f}",
        f"- σ 幂次 p = {p}（搜索 {P_GRID}），σ 截顶 c = {cap}；截断模式 `{clip_mode}`（J：{json.dumps({k: round(v, 4) for k, v in clip_scores.items()})}），"
        f"OOF 截断比例 {np.mean(clip_rate):.2%}，test {test_clip:.2%}", "",
        "## 4. Walk-forward 不偏检验", "",
        "上表的权重与 (p, c) 是在同一份 OOF 上选出的，略有乐观偏差。下表中第 k 折的选择只用第 0…k−1 折：", "",
        md_wf, "", f"walk-forward 跨折拼接 OOF ρ（F1–F4）：{wf_pooled:+.4f}", "", "```json", json.dumps(wf_sel, ensure_ascii=False, indent=1, default=str), "```", "",
        "## 5. Top-20 特征重要性", "", "![Top-20](feature_importance_top20.png)", "",
    ]
    if top is not None:
        lines += [top.to_markdown(floatfmt=".4f"), ""]
    lines += ["## 6. 交付物", "",
              f"- `submissions/gemini/submission.csv`：{len(sub)} 行，列 {list(sub.columns)}，无 NaN/Inf，"
              f"std = {sub.Prediction.std():.3e}",
              f"- `submissions/gemini/model.pkl`（{size_mb:.1f} MB）：全部模型、标准化参数、融合权重、σ 幂次与截断阈值", ""]
    (REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    joblib.dump(dict(rows=rows, wf=wf_res, wf_pooled=wf_pooled, wf_sel=wf_sel, best=best, names=names,
                     prior=prior, clip_mode=clip_mode), OUT_DIR / "ensemble_result.pkl")
    print("报告 →", REPORT_DIR / "summary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", default="P", choices=sorted(ROW_SOURCES))
    ap.add_argument("--no-bag", action="store_true", help="不用 CV-Bagging（只用 final 单模型预测 test）")
    a = ap.parse_args()
    main(a.row, bag=not a.no_bag)
