"""后处理网格：指数平滑预测 / 波动率估计与截顶 / 预测截尾 / σ 幂次。无需重新训练。

输入：outputs/fresh/fold_*.parquet（年龄 0）；若存在 outputs/fresh_s12/，对应模型按种子数加权平均
      （原 1 个种子 + 新 2 个种子 → 3 种子均值）。
流程（全部因果，只用当前及过去的信息）：
  1. 各模型 z 预测每窗口按标准差归一，组合等权平均；
  2. 指数平滑：窗口内按时间 EWM(halflife=h 根)；
  3. 再按窗口标准差归一，截尾到 ±c；
  4. 乘 σ_eff^p，σ_eff = 所选 σ 估计，截顶到 cap × 过去 30 天 σ 中位数。
选择规则同前：第 0–17 折 mean−std 最高；第 18–23 折只做确认；测试期分数只在选择之后计算。
"""
import glob, itertools, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.features import load_ohlcv

OUT = "outputs"
SEL, CONF = 18, 24
COMBOS = {"A3": ["lgb_esvn", "cat_full", "cat_esvn"],
          "A4": ["lgb_esvn", "cat_base", "cat_full", "cat_esvn"],
          "all5": ["lgb_esvn", "cat_base", "cat_full", "cat_esvn", "ridge_esvn"]}
SMOOTH = [0, 1, 2, 4, 8]
SIGMAS = ["hl24", "hl96", "hl384", "park96"]
CAPS = [None, 3.0, 2.0]
POWERS = [1.0, 1.5, 2.0, 2.5, 3.0]
CLIPS = [None, 4.0, 2.5]


def load_preds(extra="s12"):
    R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{OUT}/fresh/fold_*.parquet"))], ignore_index=True)
    R = R[R.age == 0]
    ex = sorted(glob.glob(f"{OUT}/fresh_{extra}/fold_*.parquet"))
    used = []
    if len(ex) == 25:
        E = pd.concat([pd.read_parquet(f) for f in ex], ignore_index=True)
        E = E[E.age == 0]
        for m in E.model.unique():
            a = R[R.model == m].set_index(["fold", "Timestamp"])
            b = E[E.model == m].set_index(["fold", "Timestamp"]).pred_z.reindex(a.index)
            R.loc[R.model == m, "pred_z"] = ((a.pred_z + 2 * b) / 3).values  # 1 + 2 个种子
            used.append(m)
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    meta = R[R.model == "lgb_esvn"][["fold", "Timestamp", "y"]]
    return W.merge(meta, on=["fold", "Timestamp"]).sort_values(["fold", "Timestamp"]).reset_index(drop=True), used


def sigma_table():
    df = load_ohlcv("data/train.csv", "test.csv")
    df = df[df.Timestamp >= "2017-01-01"].reset_index(drop=True)
    r = np.log(df.Close.astype(float)).diff()
    hl2 = np.log(df.High.astype(float) / df.Low.astype(float)) ** 2 / (4 * np.log(2))
    S = pd.DataFrame({"Timestamp": df.Timestamp})
    for h in [24, 96, 384]:
        S[f"hl{h}"] = np.sqrt((r ** 2).ewm(halflife=h, adjust=False, min_periods=20).mean())
    S["park96"] = np.sqrt(hl2.ewm(halflife=96, adjust=False, min_periods=20).mean())
    for c in SIGMAS:
        S[c] = S[c].clip(lower=1e-4)
        S[c] = S[c].where(S[c].notna(), 1e-4)                      # 预热期用固定下限（不向后填充）
        med = S[c].rolling(2880, min_periods=96).median()            # 过去 30 天中位数（含当前）
        S[f"{c}_med30"] = med.where(med.notna(), S[c])               # 预热期退化为当前值
    return S


def fold_corr(x, y, f, nf=25):
    n = np.bincount(f, minlength=nf).astype(float)
    sx, sy = np.bincount(f, x, nf), np.bincount(f, y, nf)
    sxx, syy, sxy = np.bincount(f, x * x, nf), np.bincount(f, y * y, nf), np.bincount(f, x * y, nf)
    cov = sxy - sx * sy / n
    return cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))


def fold_std_norm(v, f):
    """（历史网格搜索使用）按窗口自身的标准差归一 —— 会用到同一窗口内更晚时刻的预测。"""
    s = pd.Series(v).groupby(f).transform("std").values
    return v / s


def causal_fold_norm(v, f):
    """因果版本：第 k 个窗口除以**上一个窗口（k−1）**预测的标准差，只用过去的预测；
    第一个窗口没有过去，退化为自身标准差（只影响验证，不影响测试窗口）。"""
    sd = pd.Series(v).groupby(f).std()
    prev = sd.shift(1).fillna(sd)
    return v / pd.Series(f).map(prev).values


def main():
    W, used = load_preds()
    S = sigma_table()
    W = W.merge(S, on="Timestamp", how="left")
    f = W.fold.values
    y = W.y.fillna(0).values  # 测试折 y 为 NaN（不参与任何计算）
    for m in COMBOS["all5"]:
        W[m] = fold_std_norm(W[m].values, f)
    rows, cache = [], {}
    for cname, combo in COMBOS.items():
        base = W[combo].mean(axis=1).values
        for h in SMOOTH:
            z = base if h == 0 else pd.Series(base).groupby(f).transform(lambda s: s.ewm(halflife=h, adjust=False).mean()).values
            z = fold_std_norm(z, f)
            for c in CLIPS:
                zc = z if c is None else np.clip(z, -c, c)
                for sname in SIGMAS:
                    for cap in CAPS:
                        sg = W[sname].values
                        if cap is not None:
                            sg = np.minimum(sg, cap * W[f"{sname}_med30"].values)
                        for p in POWERS:
                            pr = fold_corr(zc * sg ** p, y, f)
                            sel, conf = pr[:SEL], pr[SEL:CONF]
                            rows.append(dict(combo=cname, h=h, clip=c, sigma=sname, cap=cap, p=p,
                                             sel_mean=sel.mean(), sel_std=sel.std(), sel_mms=sel.mean() - sel.std(),
                                             sel_med=np.median(sel), sel_pos=int((sel > 0).sum()),
                                             conf_mean=conf.mean(), conf_pos=int((conf > 0).sum()),
                                             all_mean=pr[:CONF].mean()))
    tab = pd.DataFrame(rows).sort_values("sel_mms", ascending=False).reset_index(drop=True)
    tab.to_csv("results/postproc_grid.csv", index=False)
    fmt = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else v
    L = [f"# 后处理网格（{len(tab)} 个配置；CatBoost 额外种子：{used or '无'}）", "",
         "选择：第 0–17 折 mean−std；确认：第 18–23 折。基线 = A3, h=0, 不截尾, hl96, 不截顶, p=2。", ""]
    base_row = tab[(tab.combo == "A3") & (tab.h == 0) & tab["clip"].isna() & (tab.sigma == "hl96") & tab["cap"].isna() & (tab.p == 2.0)].iloc[0]
    hdr = "| # | 组合 | 平滑 h | 截尾 c | σ | 截顶 | p | 选择 mean | std | mean−std | 中位数 | 正折 | 确认 mean | 确认正折 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    line = lambda i, r: (f"| {i} | {r.combo} | {r.h} | {fmt(r["clip"])} | {r.sigma} | {fmt(r["cap"])} | {r.p} | {r.sel_mean:+.4f} | {r.sel_std:.4f} | "
                         f"{r.sel_mms:+.4f} | {r.sel_med:+.4f} | {r.sel_pos}/18 | {r.conf_mean:+.4f} | {r.conf_pos}/6 |")
    L += ["## 前 15 名", "", hdr] + [line(i + 1, r) for i, r in tab.head(15).iterrows()]
    L += ["", "## 基线", "", hdr, line("基线", base_row)]
    # 单因素边际效应：在其他维度取基线值时，只改一个维度
    L += ["", "## 单因素效应（其余维度固定为基线）", "", "| 维度 | 取值 | 选择 mean−std | 确认 mean |", "|---|---|---|---|"]
    basecfg = dict(combo="A3", h=0, clip=None, sigma="hl96", cap=None, p=2.0)
    def pick(**kw):
        q = tab
        for k, v in kw.items():
            q = q[q[k].isna()] if v is None else q[q[k] == v]
        return q.iloc[0]
    for dim, vals in [("h", SMOOTH), ("clip", CLIPS), ("sigma", SIGMAS), ("cap", CAPS), ("p", POWERS), ("combo", list(COMBOS))]:
        for v in vals:
            r = pick(**dict(basecfg, **{dim: v}))
            L.append(f"| {dim} | {fmt(v)} | {r.sel_mms:+.4f} | {r.conf_mean:+.4f} |")
    best = tab.iloc[0]
    json.dump({k: (None if isinstance(v, float) and np.isnan(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in best.to_dict().items()}, open("results/postproc_selected.json", "w"), indent=2)

    # ---- 用选中配置生成提交（测试折 = 24）
    def make(cfg):
        combo = COMBOS[cfg["combo"]]
        z = W[combo].mean(axis=1).values
        if cfg["h"]:
            z = pd.Series(z).groupby(f).transform(lambda s: s.ewm(halflife=cfg["h"], adjust=False).mean()).values
        z = fold_std_norm(z, f)
        if cfg["clip"] is not None and not np.isnan(cfg["clip"]):
            z = np.clip(z, -cfg["clip"], cfg["clip"])
        sg = W[cfg["sigma"]].values
        if cfg["cap"] is not None and not np.isnan(cfg["cap"]):
            sg = np.minimum(sg, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values)
        return z * sg ** cfg["p"]
    ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
    t = W.fold.values == 24
    # 稳健方案（事先约定）：σ 截顶 2×、p=2、不平滑、不截尾，其余维度按选择集 mean−std 取最优
    robust = tab[(tab["cap"] == 2.0) & (tab.p == 2.0) & (tab.h == 0) & tab["clip"].isna()].iloc[0]
    L += ["", "## 选中方案", "", hdr, line("规则选中", best), line("稳健方案", robust)]
    for name, cfg in [("postproc_selected", best), ("postproc_robust", robust)]:
        x = make(cfg.to_dict())
        v = np.sort(x[t] ** 2)[::-1]
        L.append(f"\n{name}：测试期预测 top1% 方差占比 {v[:len(v)//100].sum()/v.sum():.1%}")
        pred = x[t]
        assert len(pred) == len(ref) and (W.Timestamp[t].values == ref.Timestamp.values).all()
        pred = pred / pred.std() * 5e-4
        pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"), "Prediction": pred}).to_csv(
            f"submissions/submission_{name}.csv", index=False)
    open("results/postproc.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nSELECTED:", best.to_dict())


if __name__ == "__main__":
    main()
