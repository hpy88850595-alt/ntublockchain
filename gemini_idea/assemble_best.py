"""
组装当前 CV 最优方案并生成提交文件
==================================

最优方案（results/gemini/ablation.md，walk-forward 均值−标准差 +0.0178、F4 +0.0203）：

  - LightGBM / CatBoost / NN：第一版（72 特征，标签截断 ±8，列采样 0.6）
    → 直接使用 outputs/gemini/v1/ 中备份的预测与模型（commit bc65c8c 的代码训练）
  - Ridge：v4（77 特征 = 72 + 5 个体制交互，标签截断 ±5）
  - regime_ridge：v4（12 特征）
  - 融合：新家族区间 + std 惩罚 0.75（ensemble.py 当前配置）

Ridge 与 regime_ridge 在这里用 v4 配置重新训练（确定性，几分钟），并断言其预测与
outputs/gemini/v4/ 中的备份逐位一致；然后把五个模型放进 outputs/gemini/best/，
用 ensemble.main(src=...) 生成 submissions/gemini/submission.csv 与 model.pkl。

用法：python -m gemini_idea.assemble_best   （需要 outputs/gemini/v1/ 与 v4/ 的备份）
"""
from gemini_idea.config import OUT_DIR, REPORT_DIR, SEED, set_global_seed  # noqa: I001

import shutil

import joblib
import numpy as np

from gemini_idea import ensemble, models, train
from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, results_to_markdown

V1, V4, BEST = OUT_DIR / "v1", OUT_DIR / "v4", OUT_DIR / "best"
V4_NEW_INTER = {"z_inter_clpos_volratio", "z_inter_body_volratio", "z_inter_mom_vsurp", "z_inter_clpos_vsurp"}
V4_REGIME_COLS = [
    "z_inter_mom_volratio", "z_inter_mom30_volratio", "z_inter_clpos_trend", "z_inter_body_vsurp",
    "z_inter_rev_regime", "z_vsurp_96", "z_dlogv_96", "z_amihud_96", "z_corr_cv_16",
    "z_clpos_ewm4", "z_volratio_rv_4_96", "cal_dow_cos",
]


def main():
    set_global_seed(SEED)
    (BEST / "models").mkdir(parents=True, exist_ok=True)
    for n in ["lgb", "cat", "nn"]:
        shutil.copy(V1 / f"preds_{n}.pkl", BEST / f"preds_{n}.pkl")
        shutil.copy(V1 / "models" / f"{n}.pkl", BEST / "models" / f"{n}.pkl")

    # v4 线性模型：77 特征（去掉 v5 新增的 4 个交互）、regime_ridge 12 特征
    full, train_df, test_df, cols = train.load_frames()
    cols_v4 = [c for c in cols if c not in V4_NEW_INTER]
    models.REGIME_COLS = V4_REGIME_COLS
    train.OUT_DIR = BEST
    splitter = PurgedEmbargoTimeSeriesSplit()
    for n in ["ridge", "regime_ridge"]:
        out = train.run_model(n, full, train_df, test_df, cols_v4, splitter)
        ref = joblib.load(V4 / f"preds_{n}.pkl")
        assert np.array_equal(out["oof"], ref["oof"], equal_nan=True) and np.array_equal(out["test"], ref["test"]), \
            f"{n} 与 v4 备份不一致"
        print(f"  {n}: 与 v4 备份逐位一致")

    names = ["lgb", "cat", "ridge", "nn", "regime_ridge"]
    md = results_to_markdown(train.score_table(names, train_df, splitter))
    (REPORT_DIR / "model_scores.md").write_text(
        "# 各单模 OOF Pearson（最优组合：第一版 LGB/Cat/NN + v4 Ridge + v4 regime_ridge）\n\n" + md + "\n",
        encoding="utf-8")
    train.OUT_DIR = OUT_DIR              # 特征缓存仍在 outputs/gemini/
    ensemble.main(src=str(BEST))


if __name__ == "__main__":
    main()
