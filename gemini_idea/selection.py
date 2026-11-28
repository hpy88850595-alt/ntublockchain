"""
Phase 3：因子精简 (Feature selection)
=====================================

**只使用第一个 CV 验证块之前的数据**（训练期 2018-01-01 → F0 验证块开始前的
embargo 截止点）。如果用 feature_report.md 里各验证块上的 IC 来筛选，验证期的
标签就会参与特征选择，OOF 分数会被系统性高估；这里的筛选对所有 5 折和最终
模型都是"过去"的信息。

规则（只作用于 68 个基础 z 因子；交互因子与日历编码始终保留）：

1. **漂移 + 不一致剔除**：把截止点前 5 年切成 5 个一年块，计算每块上因子与
   Target 的 Pearson IC；``sign_consistency`` = 同号块数（3–5）。
   若 sign_consistency ≤ 3 **且** 2018 年起各年均值极差高于中位数，则剔除。
2. **共线性剔除**：剩余因子按截止点前整体 |IC| 降序贪心保留，与已保留因子
   |corr| > 0.85 的剔除。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gemini_idea.cv import pearson

SELECT_START = "2018-01-01"
N_BLOCKS = 5
SIGN_MAX_DROP = 3
CORR_MAX = 0.85
ALWAYS_KEEP = ("z_inter_", "cal_")


def select_features(train_df: pd.DataFrame, candidates: list[str], cutoff: pd.Timestamp
                    ) -> tuple[list[str], pd.DataFrame]:
    """返回 (入选特征, 每个基础因子的统计与剔除原因)。cutoff 之后的行不参与。"""
    d = train_df[(train_df["Timestamp"] >= SELECT_START) & (train_df["Timestamp"] < cutoff)]
    y = d["Target"].to_numpy()
    base = [c for c in candidates if not c.startswith(ALWAYS_KEEP)]
    keep_always = [c for c in candidates if c.startswith(ALWAYS_KEEP)]

    edges = [cutoff - pd.DateOffset(years=N_BLOCKS - i) for i in range(N_BLOCKS + 1)]
    blocks = [(d["Timestamp"] >= a) & (d["Timestamp"] < b) for a, b in zip(edges[:-1], edges[1:])]
    years = d["Timestamp"].dt.year
    rows = []
    for c in base:
        x = d[c].to_numpy(dtype="float64")
        ics = np.array([pearson(y[m.to_numpy()], x[m.to_numpy()]) for m in blocks])
        ym = d[c].groupby(years).mean()
        rows.append(dict(feature=c, ic_all=pearson(y, x),
                         sign_consistency=int(max((ics > 0).sum(), (ics < 0).sum())),
                         yearly_mean_range=float(ym.max() - ym.min())))
    st = pd.DataFrame(rows).set_index("feature")
    drift_thr = st["yearly_mean_range"].median()
    st["reason"] = ""
    rule1 = (st["sign_consistency"] <= SIGN_MAX_DROP) & (st["yearly_mean_range"] > drift_thr)
    st.loc[rule1, "reason"] = f"符号一致性≤{SIGN_MAX_DROP} 且漂移>{drift_thr:.3f}"

    remain = st.index[~rule1].tolist()
    corr = d[remain].iloc[::4].corr().abs()          # 每 4 行取 1 行估计相关，足够稳定
    kept: list[str] = []
    for c in sorted(remain, key=lambda c: -abs(st.loc[c, "ic_all"])):
        hit = [k for k in kept if corr.loc[c, k] > CORR_MAX]
        if hit:
            st.loc[c, "reason"] = f"与 {hit[0]} 共线 |corr|={corr.loc[c, hit[0]]:.2f}"
        else:
            kept.append(c)
    selected = [c for c in candidates if c in kept] + keep_always
    st["selected"] = st.index.isin(kept)
    st = st.assign(_a=st["ic_all"].abs()).sort_values(["selected", "_a"], ascending=[False, False])
    return selected, st.drop(columns="_a")
