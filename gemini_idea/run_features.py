"""
Module 1 + 2 入口：构建特征 → 防泄露自检 → CV 切分 → 单因子 IC 报告
=================================================================

用法::

    python -m gemini_idea.run_features            # 完整运行
    python -m gemini_idea.run_features --skip-tamper   # 跳过较慢的篡改测试

输出:
    outputs/gemini/features.parquet     拼接表上的全部候选特征 + Timestamp/Target/is_test
    outputs/gemini/feature_cols.json    Phase 3 精简后实际入模的特征（train.py 读取）
    results/gemini/feature_report.md    特征清单、篡改测试结果、CV 切分、单因子 IC
"""
from __future__ import annotations

from gemini_idea.config import SEED, OUT_DIR, REPORT_DIR, set_global_seed  # noqa: I001  (必须最先导入)

import argparse
import json
import time

import numpy as np
import pandas as pd

from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, pearson, results_to_markdown
from gemini_idea.data import concat_train_test, load_raw, split_at
from gemini_idea.features import build_features
from gemini_idea import leakage
from gemini_idea.selection import CORR_MAX, select_features


def feature_ic_table(train_df: pd.DataFrame, feature_cols: list[str],
                     splitter: PurgedEmbargoTimeSeriesSplit) -> pd.DataFrame:
    """每个特征在 5 个验证块上与 Target 的 Pearson 相关（单因子 IC）。

    只用于检查特征是否有信号、方向是否稳定；不参与任何特征筛选的"拟合"。
    """
    y = train_df["Target"].to_numpy()
    folds = list(splitter.split(len(train_df)))
    rows = []
    for c in feature_cols:
        x = train_df[c].to_numpy(dtype=float)
        ics = [pearson(y[va], x[va]) for _, va in folds]
        arr = np.array(ics)
        rows.append(dict(feature=c, **{f"F{i}": v for i, v in enumerate(ics)},
                         mean_ic=arr.mean(), sign_consistency=max((arr > 0).sum(), (arr < 0).sum()),
                         nan_rate_val=float(np.isnan(x[folds[0][1][0]:]).mean())))
    return pd.DataFrame(rows).sort_values("mean_ic", key=np.abs, ascending=False)


def stationarity_table(train_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """平稳性诊断：2018 年以后各年均值与标准差的离散程度。z-score 后应接近 0 / 1。"""
    d = train_df[train_df["Timestamp"] >= "2018-01-01"]
    g = d.groupby(d["Timestamp"].dt.year)[feature_cols]
    mu, sd = g.mean(), g.std()
    return pd.DataFrame({"yearly_mean_range": mu.max() - mu.min(),
                         "yearly_std_min": sd.min(), "yearly_std_max": sd.max()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tamper", action="store_true")
    args = ap.parse_args()
    set_global_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    t = time.time()
    train, test = load_raw()
    df, test_start = concat_train_test(train, test)
    print(f"拼接表 {df.shape}，test 起点 {test_start}")

    feats, feature_cols = build_features(df)
    full = pd.concat([df[["Timestamp", "Target", "is_test"]], feats], axis=1)
    train_df, test_df = split_at(full, test_start)
    print(f"特征 {len(feature_cols)} 个；train {train_df.shape}，test {test_df.shape}，"
          f"用时 {time.time() - t:.1f}s")

    # test 开头必须已有完整回看窗口：test 中任何特征都不应是 NaN
    test_nan = test_df[feature_cols].isna().sum()
    assert test_nan.sum() == 0, f"test 中存在 NaN 特征: {test_nan[test_nan > 0].to_dict()}"
    assert np.isfinite(test_df[feature_cols].to_numpy()).all()
    print("test 区间特征无 NaN / Inf（回看窗口完整）")

    tamper = None
    if not args.skip_tamper:
        tamper = leakage.run_all(df, test_start, feature_cols)
    else:
        leakage.column_checks(feature_cols)
        assert not leakage.static_scan()

    # ---------------- Module 1：CV 切分与基线 ----------------
    splitter = PurgedEmbargoTimeSeriesSplit()
    folds_desc = splitter.describe(train_df["Timestamp"])
    print(folds_desc.to_string(index=False))

    y = train_df["Target"].to_numpy()
    folds = list(splitter.split(len(train_df)))
    baselines = []
    for name, col, sign in [("反转基线: −z_mom_15m", "z_mom_15m", -1),
                            ("反转基线: −z_clpos", "z_clpos", -1),
                            ("动量基线: +z_mom_24h", "z_mom_24h", +1)]:
        oof = np.full(len(y), np.nan)
        for _, va in folds:
            oof[va] = sign * train_df[col].to_numpy()[va]
        baselines.append(evaluate_oof(y, oof, folds, name))
    base_md = results_to_markdown(baselines)
    print(base_md)

    # ---------------- Phase 3：因子精简（只用 F0 训练截止点之前的数据） ----------------
    cutoff = train_df["Timestamp"].iloc[folds[0][0][-1] + 1]
    selected, sel_tab = select_features(train_df, feature_cols, cutoff)
    (OUT_DIR / "feature_cols.json").write_text(json.dumps(selected, indent=1), encoding="utf-8")
    n_base = sum(not c.startswith(("z_inter_", "cal_")) for c in selected)
    print(f"因子精简：候选 {len(feature_cols)} → 入选 {len(selected)}（基础 {n_base} + 交互/日历 "
          f"{len(selected) - n_base}），筛选数据截止 {cutoff}")

    ic = feature_ic_table(train_df, feature_cols, splitter)
    st = stationarity_table(train_df, feature_cols)

    full.to_parquet(OUT_DIR / "features.parquet", index=False)

    # ---------------- 报告 ----------------
    lines = ["# gemini-idea · Module 1 + 2 特征报告", "",
             f"- 拼接表：{len(df):,} 行；train {len(train_df):,} 行，test {len(test_df):,} 行；"
             f"test 起点 `{test_start}`",
             f"- 特征数：{len(feature_cols)}（{sum(c.startswith('z_') for c in feature_cols)} 个因果 z-score "
             f"因子 + {sum(c.startswith('cal_') for c in feature_cols)} 个日历编码）",
             f"- 因果 z-score 窗口：30 天（2880 根），统计量 shift(1) 不含当前行，常数截断 ±5",
             "- test 区间特征：无 NaN / Inf", ""]
    if tamper is not None:
        lines += ["## 防泄露自检", "",
                  "静态源码扫描 PASS；列检查 PASS；未来篡改测试结果：", "",
                  tamper.to_markdown(index=False), ""]
    lines += ["## CV 切分（5 折扩展窗口，purge 1 + embargo 96）", "",
              folds_desc.to_markdown(index=False), "",
              "## 单因子基线（OOF Pearson）", "", base_md, "",
              "## 单因子 IC（按 |均值| 降序，前 30）", "",
              ic.head(30).to_markdown(index=False, floatfmt="+.4f"), "",
              "## 平稳性诊断（2018 起各年均值极差 / 标准差范围，前 15 个均值极差最大者）", "",
              st.sort_values("yearly_mean_range", ascending=False).head(15).to_markdown(floatfmt=".3f"), "",
              "## Phase 3 因子精简", "",
              f"只用 `{cutoff}` 之前（第一个 CV 验证块的 embargo 之前）的训练数据：符号一致性 ≤ 3 且年度漂移高于中位数的剔除，"
              f"再按 |IC| 贪心去除 |corr| > {CORR_MAX} 的共线因子；交互因子与日历编码始终保留。", "",
              f"候选 {len(feature_cols)} → **入选 {len(selected)}**（基础因子 {n_base}，交互 + 日历 {len(selected) - n_base}）。", "",
              sel_tab.to_markdown(floatfmt="+.4f"), "",
              "## 入选特征", "", ", ".join(f"`{c}`" for c in selected), "",
              "## 全部候选特征", "", ", ".join(f"`{c}`" for c in feature_cols), ""]
    (REPORT_DIR / "feature_report.md").write_text("\n".join(lines), encoding="utf-8")
    ic.to_csv(REPORT_DIR / "feature_ic.csv", index=False)
    print(f"完成，总用时 {time.time() - t:.1f}s；报告 → {REPORT_DIR / 'feature_report.md'}")


if __name__ == "__main__":
    main()
