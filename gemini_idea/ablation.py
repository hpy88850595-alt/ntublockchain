"""
各阶段消融（walk-forward，F1–F4）
=================================

同一套 Phase 1 融合规则（风险调整目标 + 家族权重约束 + p ≤ 1），作用于不同版本的
模型预测。每一行的第 k 折权重 / p / 截断模式只用第 0..k−1 折选择，因此是不偏的。

版本目录（outputs/gemini/ 下，不入库）:
  v1/  第一版：72 特征，全局 Pearson 损失的 NN
  v2/  Phase 2：时间衰减模型（已回滚；recent 模型的预测未备份，其结果见 phase12_ablation.md）
  v3/  Phase 3 精简 + 交互特征（53 个）+ Phase 4 局部 Pearson 损失 NN（已回滚）
  ./   当前 v4：72 + 5 交互特征，GBDT 列采样 0.25，标签 clip ±5，第一版 NN，regime_ridge

用法：python -m gemini_idea.ablation
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np

from gemini_idea import ensemble as E
from gemini_idea.config import OUT_DIR, REPORT_DIR
from gemini_idea.cv import evaluate_oof, pearson

full, tr, te, cols = E.load_frames()
sig = E.sigma_eff_table(full)
y = tr["Target"].to_numpy()
lines = ["| 方案 | F1 | F2 | F3 | F4 | 均值 | 均值−标准差 | 拼接 ρ |", "|---|---|---|---|---|---|---|---|"]


def run(label: str, sources: dict[str, Path]) -> None:
    """sources: 模型名 → 该模型 preds_<name>.pkl 所在目录（可混合不同版本）。"""
    if not all((d / f"preds_{n}.pkl").exists() for n, d in sources.items()):
        print(f"跳过（缺少预测文件）：{label}")
        return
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
    line = (f"| {label} | " + " | ".join(f"{v:+.4f}" for v in r["fold_rho"])
            + f" | {r['mean']:+.4f} | {r['mean_minus_std']:+.4f} | {pearson(y[va], wf[va]):+.4f} |")
    lines.append(line)
    print(line)


V1, V2, V3, CUR = OUT_DIR / "v1", OUT_DIR / "v2", OUT_DIR / "v3", OUT_DIR
FOUR = ["lgb", "cat", "ridge", "nn"]
run("v1 模型 + Phase 1（基线）", {n: V1 for n in FOUR})
run("Phase 2 时间衰减模型（不含 recent）+ Phase 1", {n: V2 for n in FOUR})
run("Phase 3 + Phase 4 + Phase 1", {n: V3 for n in FOUR})
run("v4：仅新 GBDT（colsample 0.25 + 交互特征）+ v1 Ridge/NN", {"lgb": CUR, "cat": CUR, "ridge": V1, "nn": V1})
run("v4：v1 模型 + regime_ridge", {**{n: V1 for n in FOUR}, "regime_ridge": CUR})
run("v1 LGB/Cat/NN + v4 Ridge + regime_ridge", {"lgb": V1, "cat": V1, "ridge": CUR, "nn": V1, "regime_ridge": CUR})
run("**v4 全部（新 GBDT/Ridge + v1 NN + regime_ridge）+ Phase 1**", {n: CUR for n in FOUR + ["regime_ridge"]})

(REPORT_DIR / "ablation.md").write_text(
    "# 各阶段消融（walk-forward，F1–F4；权重只用更早折选择）\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
