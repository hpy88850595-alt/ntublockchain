"""
各阶段消融（walk-forward，F1–F4）
=================================

同一套 Phase 1 融合流程（风险调整目标 + 家族权重约束 + p ≤ 1 + z 模式截断），作用于
不同版本的模型预测；每一行第 k 折的权重 / p / 截断模式只用第 0..k−1 折选择，因此是不偏的。

融合配置:
  old：家族区间 cat 0.30–0.55 / lgb 0.25–0.45 / ridge 0.05–0.20 / nn 0.05–0.15 /
       regime 0.05–0.15，std 惩罚 0.5
  new：家族区间 cat 0.20–0.45 / lgb 0.20–0.40 / ridge 0.10–0.30 / regime 0.10–0.30 /
       nn 0.00–0.12，std 惩罚 0.75（= ensemble.py 当前配置）

版本目录（outputs/gemini/ 下，不入库）:
  v1/  第一版：72 特征，GBDT 列采样 0.6，标签截断 ±8
  v2/  Phase 2：时间衰减模型（已回滚；recent 模型结果见 phase12_ablation.md）
  v3/  Phase 3 精简 + 交互特征（53 个）+ Phase 4 局部 Pearson 损失 NN（已回滚）
  v4/  77 特征，GBDT 列采样 0.25（已回滚），Ridge ±5，12 特征 regime_ridge
  ./   当前 v5：81 特征，第一版 GBDT 超参 + ±5，Ridge ±5，16 特征 regime_ridge，第一版 NN

用法：python -m gemini_idea.ablation
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np

from gemini_idea import ensemble as E
from gemini_idea.config import OUT_DIR, REPORT_DIR
from gemini_idea.cv import evaluate_oof, pearson

OLD = dict(bounds={"cat": (0.30, 0.55), "lgb": (0.25, 0.45), "ridge": (0.05, 0.20), "nn": (0.05, 0.15),
                   "regime": (0.05, 0.15)}, risk=0.5)
NEW = dict(bounds=dict(E.FAMILY_BOUNDS), risk=E.RISK_LAMBDA)

full, tr, te, cols = E.load_frames()
sig = E.sigma_eff_table(full)
y = tr["Target"].to_numpy()
lines = ["| 方案 | 融合配置 | F1 | F2 | F3 | F4 | 均值 | 均值−标准差 | 拼接 ρ |",
         "|---|---|---|---|---|---|---|---|---|"]


def run(label: str, sources: dict[str, Path], cfg: dict = OLD, cfg_name: str = "old") -> None:
    """sources: 模型名 → 该模型 preds_<name>.pkl 所在目录（可混合不同版本）。"""
    if not all((d / f"preds_{n}.pkl").exists() for n, d in sources.items()):
        print(f"跳过（缺少预测文件）：{label}")
        return
    E.FAMILY_BOUNDS, E.RISK_LAMBDA = cfg["bounds"], cfg["risk"]
    with tempfile.TemporaryDirectory() as tmp:
        for n, d in sources.items():
            shutil.copy(d / f"preds_{n}.pkl", Path(tmp) / f"preds_{n}.pkl")
        E.OUT_DIR = Path(tmp)
        U = E.Units(list(sources), tr, te, sig)
    keys, folds = U.fold_keys(), U.folds
    wf = np.full(len(tr), np.nan)
    for k in keys[1:]:
        b = E.select(U, keys[:k])
        cm, _ = E.select_clip(U, keys[:k], b["w"], b["p"], b["cap"])
        wf[folds[k][1]] = E.clip_output(U.data[k], b["w"], b["p"], b["cap"], cm)[0]
    r = evaluate_oof(y, wf, folds[1:], label, 1)
    va = np.concatenate([v for _, v in folds[1:]])
    line = (f"| {label} | {cfg_name} | " + " | ".join(f"{v:+.4f}" for v in r["fold_rho"])
            + f" | {r['mean']:+.4f} | {r['mean_minus_std']:+.4f} | {pearson(y[va], wf[va]):+.4f} |")
    lines.append(line)
    print(line)


V1, V2, V3, V4, CUR = (OUT_DIR / v for v in ("v1", "v2", "v3", "v4", "."))
FOUR = ["lgb", "cat", "ridge", "nn"]
FIVE = FOUR + ["regime_ridge"]
run("v1 模型（基线）", {n: V1 for n in FOUR})
run("Phase 2 时间衰减模型（不含 recent）", {n: V2 for n in FOUR})
run("Phase 3 + Phase 4", {n: V3 for n in FOUR})
run("v4 全部（GBDT 列采样 0.25 + Ridge ±5 + 12 特征 regime_ridge）", {n: V4 for n in FIVE})
run("v1 LGB/Cat/NN + v4 Ridge + v4 regime_ridge", {"lgb": V1, "cat": V1, "ridge": V4, "nn": V1, "regime_ridge": V4})
run("v1 LGB/Cat/NN + v4 Ridge + v4 regime_ridge", {"lgb": V1, "cat": V1, "ridge": V4, "nn": V1, "regime_ridge": V4},
    NEW, "new")
run("v1 LGB/Cat/NN + 当前 Ridge + 16 特征 regime_ridge", {"lgb": V1, "cat": V1, "ridge": CUR, "nn": V1,
    "regime_ridge": CUR})
run("Restored GBDT (±5 clip) + new Ridge + 16-feat regime_ridge", {n: CUR for n in FIVE}, OLD, "old")
run("**Restored GBDT (±5 clip) + new Ridge + 16-feat regime_ridge（最终）**", {n: CUR for n in FIVE}, NEW, "new")

(REPORT_DIR / "ablation.md").write_text(
    "# 各阶段消融（walk-forward，F1–F4；权重只用更早折选择）\n\n"
    "融合配置 old = 旧家族区间 + std 惩罚 0.5；new = 新家族区间 + std 惩罚 0.75（见 ablation.py 文档）。\n\n"
    + "\n".join(lines) + "\n", encoding="utf-8")
