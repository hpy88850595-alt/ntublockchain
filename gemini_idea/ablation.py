"""Phase 1 / Phase 2 消融：同一套 Phase 1 融合规则，分别作用于
(a) 第一版模型（无时间衰减，备份在 outputs/gemini/v1/）、(b) Phase 2 衰减模型、(c) Phase 2 全部模型（含 recent）。
只报告 walk-forward 结果（第 k 折的权重 / p / 截断模式只用更早折选择）。

用法：python -m gemini_idea.ablation  （需先把第一版 preds_*.pkl 备份到 outputs/gemini/v1/）
"""
import numpy as np
from gemini_idea import ensemble as E
from gemini_idea.config import OUT_DIR
from gemini_idea.cv import evaluate_oof, pearson
full, tr, te, cols = E.load_frames()
sig = E.sigma_eff_table(full); y = tr["Target"].to_numpy()

def run(label, d, names):
    E.OUT_DIR = d
    U = E.Units(names, tr, te, sig); keys = U.fold_keys(); folds = U.folds
    wf = np.full(len(tr), np.nan)
    for k in keys[1:]:
        b = E.select(U, keys[:k]); cm, _ = E.select_clip(U, keys[:k], b["w"], b["p"], b["cap"])
        wf[folds[k][1]] = E.clip_output(U.data[k], b["w"], b["p"], b["cap"], cm)[0]
    r = evaluate_oof(y, wf, folds[1:], label, 1)
    va = np.concatenate([v for _, v in folds[1:]])
    print(f"| {label} | " + " | ".join(f"{v:+.4f}" for v in r["fold_rho"]) + f" | {r['mean']:+.4f} | {r['mean_minus_std']:+.4f} | {pearson(y[va], wf[va]):+.4f} |")

lines = []
print = lambda s, _p=print: (lines.append(s), _p(s))
print("| 方案 | F1 | F2 | F3 | F4 | 均值 | 均值−标准差 | 拼接 ρ |\n|---|---|---|---|---|---|---|---|")
v1, v2 = OUT_DIR / "v1", OUT_DIR
run("v1 模型（无衰减）+ Phase 1 融合", v1, ["lgb", "cat", "ridge", "nn"])
run("Phase 2 衰减模型（不含 recent）+ Phase 1", v2, ["lgb", "cat", "ridge", "nn"])
run("Phase 2 全部（含 recent）+ Phase 1", v2, ["lgb", "cat", "ridge", "nn", "lgb_recent", "ridge_recent"])

from gemini_idea.config import REPORT_DIR
(REPORT_DIR / "phase12_ablation.md").write_text(
    "# Phase 1 / Phase 2 消融（walk-forward，F1–F4）\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
