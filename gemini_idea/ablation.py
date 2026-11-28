"""
各阶段消融（walk-forward，F1–F4）
=================================

同一套 Phase 1 融合流程（风险调整目标 + 家族权重约束 + p ≤ 1 + z 模式截断），作用于
不同版本的模型预测；每一行第 k 折的权重 / p / 截断模式只用第 0..k−1 折选择，因此是不偏的。
CV-Bagging 行使用 train.py 中的 oof_bag：验证块 k 由折内模型 F0..Fk 的标准化预测等权平均
（与测试集用 F0..F4 + final 平均的处境一致）。

融合配置:
  old：家族区间 cat 0.30–0.55 / lgb 0.25–0.45 / ridge 0.05–0.20 / nn 0.05–0.15 / regime 0.05–0.15，
       std 惩罚 0.5
  new：ensemble.py 当前配置（无 xgb：cat 0.20–0.45 / lgb 0.20–0.40 / ridge 0.10–0.30 /
       regime 0.10–0.30 / nn 0.00–0.12；有 xgb：cat 0.15–0.40 / lgb 0.15–0.35 / xgb 0.10–0.30），
       std 惩罚 0.75

历史版本目录（outputs/gemini/ 下，不入库）: v1/ 第一版，v2/ Phase 2，v3/ Phase 3+4，v4/、
当前训练结果在 runs/base/（底座 + xgb）与 runs/newfeat/（lgb/cat/xgb 使用 72 + 12 新因子）。

用法：python -m gemini_idea.ablation
"""
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np

from gemini_idea import ensemble as E
from gemini_idea.config import OUT_DIR, REPORT_DIR, SEED
from gemini_idea.cv import evaluate_oof, pearson

OLD = dict(bounds={"cat": (0.30, 0.55), "lgb": (0.25, 0.45), "ridge": (0.05, 0.20), "nn": (0.05, 0.15),
                   "regime": (0.05, 0.15)}, risk=0.5)
NEW = dict(bounds=dict(E.FAMILY_BOUNDS), risk=E.RISK_LAMBDA)

full, tr, te, cols = E.load_frames()
sig = E.sigma_eff_table(full)
y = tr["Target"].to_numpy()
lines = ["| 方案 | 融合配置 | CV-Bagging | F1 | F2 | F3 | F4 | 均值 | 均值−标准差 | 拼接 ρ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
results = {}


def run(label: str, sources: dict[str, Path], cfg: dict = NEW, cfg_name: str = "new", bag: bool = False) -> None:
    """sources: 模型名 → 该模型 preds_<name>.pkl 所在目录（可混合不同版本）。"""
    if not all((d / f"preds_{n}.pkl").exists() for n, d in sources.items()):
        print(f"跳过（缺少预测文件）：{label}")
        return
    E.FAMILY_BOUNDS, E.RISK_LAMBDA = cfg["bounds"], cfg["risk"]
    with tempfile.TemporaryDirectory() as tmp:
        for n, d in sources.items():
            shutil.copy(d / f"preds_{n}.pkl", Path(tmp) / f"preds_{n}.pkl")
        E.OUT_DIR = Path(tmp)
        U = E.Units(list(sources), tr, te, sig, bag=bag)
    keys, folds = U.fold_keys(), U.folds
    wf = np.full(len(tr), np.nan)
    for k in keys[1:]:
        b = E.select(U, keys[:k])
        cm, _ = E.select_clip(U, keys[:k], b["w"], b["p"], b["cap"])
        wf[folds[k][1]] = E.clip_output(U.data[k], b["w"], b["p"], b["cap"], cm)[0]
    r = evaluate_oof(y, wf, folds[1:], label, 1)
    va = np.concatenate([v for _, v in folds[1:]])
    r["pooled"] = pearson(y[va], wf[va])
    results[label] = r
    line = (f"| {label} | {cfg_name} | {'是' if bag else '否'} | " + " | ".join(f"{v:+.4f}" for v in r["fold_rho"])
            + f" | {r['mean']:+.4f} | {r['mean_minus_std']:+.4f} | {r['pooled']:+.4f} |")
    lines.append(line)
    print(line)


def repro_checks(base: Path) -> list[str]:
    """seed 42 成员与历史版本逐位比较：lgb/cat/nn ↔ v1，ridge/regime_ridge ↔ v4。"""
    out = ["| 模型 | 对照版本 | seed 42 OOF 逐位一致 |", "|---|---|---|"]
    for n, ref_dir in [("lgb", "v1"), ("cat", "v1"), ("nn", "v1"), ("ridge", "v4"), ("regime_ridge", "v4")]:
        a, b = base / f"preds_{n}.pkl", OUT_DIR / ref_dir / f"preds_{n}.pkl"
        if a.exists() and b.exists():
            same = np.array_equal(joblib.load(a)["oof_seeds"][SEED], joblib.load(b)["oof"], equal_nan=True)
            out.append(f"| {n} | {ref_dir} | {'是' if same else '否'} |")
    return out


V1, V2, V3, V4 = (OUT_DIR / v for v in ("v1", "v2", "v3", "v4"))
BASE, NEWF = E.RUNS_DIR / "base", E.RUNS_DIR / "newfeat"
FOUR = ["lgb", "cat", "ridge", "nn"]
FIVE = FOUR + ["regime_ridge"]

# ---- 历史 ----
run("v1 模型（第一版基线）", {n: V1 for n in FOUR}, OLD, "old")
run("Phase 2 时间衰减模型", {n: V2 for n in FOUR}, OLD, "old")
run("Phase 3 + Phase 4", {n: V3 for n in FOUR}, OLD, "old")
run("v4 全部（GBDT 列采样 0.25）", {n: V4 for n in FIVE}, OLD, "old")
run("上一版最优：v1 LGB/Cat/NN + v4 Ridge + 12 特征 regime_ridge",
    {"lgb": V1, "cat": V1, "ridge": V4, "nn": V1, "regime_ridge": V4})

# ---- 本轮 ----
rows = {r: {n: OUT_DIR / d for n, d in src.items()} for r, src in E.ROW_SOURCES.items()}
run("Row A 不含 Bagging：底座 + 3 种子平均", rows["A"])
run("**Row A**：底座 + 3 种子平均 + CV-Bagging", rows["A"], bag=True)
run("Row B 不含 Bagging：Row A + XGBoost", rows["B"])
run("**Row B**：Row A + XGBoost（Pseudo-Huber）", rows["B"], bag=True)
run("**Row C**：Row B，lgb/cat/xgb 使用 72 + 12 新因子", rows["C"], bag=True)
run("Row C′：只有 xgb 使用新因子（lgb/cat 保持 72）",
    {**rows["B"], "xgb": NEWF / "."}, bag=True)

(REPORT_DIR / "ablation.md").write_text(
    "# 各阶段消融（walk-forward，F1–F4；权重只用更早折选择）\n\n"
    "融合配置 old = 旧家族区间 + std 惩罚 0.5；new = 当前家族区间 + std 惩罚 0.75（见 ablation.py 文档）。"
    "CV-Bagging 列为“是”时，验证块 k 的单模预测 = 折内模型 F0..Fk 的标准化预测等权平均。\n\n"
    + "\n".join(lines) + "\n\n## seed 42 复现性检查\n\n" + "\n".join(repro_checks(BASE)) + "\n",
    encoding="utf-8")
joblib.dump(results, OUT_DIR / "ablation_results.pkl")
