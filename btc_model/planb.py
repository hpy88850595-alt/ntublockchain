"""方案 B：训练数据按时间分段 —— 近期窗口模型（1 年 / 2 年）与全历史模型融合。

变体（事先固定）：
  B0 = A3（lgb_esvn + cat_full + cat_esvn，全历史）
  B1 = A3 + 2 年窗口版本；B2 = A3 + 1 年窗口版本；B3 = A3 + 1 年 + 2 年
  B4 = 仅 2 年窗口；B5 = 仅 1 年窗口
每个变体走相同流程：z 归一等权 → park96 σ 截顶 2× → p=3 → 周末权重（walk-forward, λ=1）。
选择：第 6–17 折 mean−std；确认：第 18–23 折；测试期分数只在选择之后计算。
"""
import glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.postproc import load_preds, sigma_table, fold_corr, fold_std_norm
from btc_model.segment_weight import segments, MIN_HIST, SEL, CONF

A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
W1 = [m + "_w1y" for m in A3]
W2 = [m + "_w2y" for m in A3]
VARIANTS = {"B0 A3": A3, "B1 A3+2y": A3 + W2, "B2 A3+1y": A3 + W1, "B3 A3+1y+2y": A3 + W1 + W2,
            "B4 仅2y": W2, "B5 仅1y": W1}


def main():
    cfg = json.load(open("results/postproc_selected.json"))
    seg = json.load(open("results/segment_selected.json"))
    W, _ = load_preds()
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("outputs/fresh_win/fold_*.parquet"))])
    assert E.fold.nunique() == 25
    E = E[E.age == 0].pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    W = W.merge(E, on=["fold", "Timestamp"], how="left")
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    F = pd.read_parquet("outputs/features_esvn.parquet", columns=["Timestamp", "ret_96", "volz_96", "sigma"])
    W = W.merge(F, on="Timestamp", how="left")
    f = W.fold.values
    y = W.y.fillna(0).values
    for m in A3 + W1 + W2:
        W[m] = fold_std_norm(W[m].values, f)
    sg = np.minimum(W[cfg["sigma"]].values, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values) ** cfg["p"]
    G = segments(W)

    def run(models, seg_on=True):
        z = fold_std_norm(W[models].mean(axis=1).values, f)
        x = z * sg
        if not seg_on:
            return x
        overall = fold_corr(z, y, f)[:24]
        sc = {}
        for d in seg["dims"]:
            for lv in np.unique(G[d]):
                m = (G[d] == lv).values
                sc[(d, lv)] = fold_corr(z[m], y[m], f[m])[:24]
        out = x.copy()
        for k in range(MIN_HIST, 25):
            rows = f == k
            w = np.ones(rows.sum())
            for d in seg["dims"]:
                g = G[d].values[rows]
                for lv in np.unique(g):
                    r = np.nanmean(sc[(d, lv)][:k]) / np.mean(overall[:k])
                    w[g == lv] *= np.clip(1 + seg["lam"] * (r - 1), 0.5, 2.0)
            out[rows] = x[rows] * np.clip(w, 0.5, 2.0)
        return out

    L = ["# 方案 B：近期窗口模型（训练数据按时间分段）", "",
         "## 单模型（z 空间 × σ¹，年龄 0）", "", "| 模型 | 窗口 | 第 6–17 折 mean | 第 18–23 折 mean |", "|---|---|---|---|"]
    for m in A3:
        for name, win in [(m, "全历史"), (m + "_w2y", "2 年"), (m + "_w1y", "1 年")]:
            pr = fold_corr(W[name].values * W.sigma.values, y, f)
            L.append(f"| {m} | {win} | {pr[list(SEL)].mean():+.4f} | {pr[list(CONF)].mean():+.4f} |")
    L += ["", "## 融合变体（相同后处理 + 周末权重）", "",
          "| 变体 | 模型数 | 选择 mean | std | mean−std | 胜 B0 折数 | 确认 mean | 胜 B0 折数 | 无分组加权时 mean−std |",
          "|---|---|---|---|---|---|---|---|---|"]
    res, outs = [], {}
    p0 = fold_corr(run(A3), y, f)
    for name, models in VARIANTS.items():
        x = run(models)
        pr = fold_corr(x, y, f)
        pn = fold_corr(run(models, seg_on=False), y, f)
        s, c = pr[list(SEL)], pr[list(CONF)]
        r = dict(name=name, n=len(models), sel_mean=s.mean(), sel_std=s.std(), sel_mms=s.mean() - s.std(),
                 win_sel=int((s > p0[list(SEL)]).sum()), conf_mean=c.mean(), win_conf=int((c > p0[list(CONF)]).sum()),
                 noseg_mms=pn[list(SEL)].mean() - pn[list(SEL)].std())
        res.append(r)
        outs[name] = x
        L.append(f"| {name} | {r['n']} | {r['sel_mean']:+.4f} | {r['sel_std']:.4f} | {r['sel_mms']:+.4f} | {r['win_sel']}/12 | "
                 f"{r['conf_mean']:+.4f} | {r['win_conf']}/6 | {r['noseg_mms']:+.4f} |")
    tab = pd.DataFrame(res).sort_values("sel_mms", ascending=False)
    best = tab.iloc[0]
    L += ["", f"**选中：{best['name']}**（第 6–17 折 mean−std 最高）"]
    tab.to_csv("results/planb_grid.csv", index=False)

    ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
    t = f == 24
    assert t.sum() == len(ref) and (W.Timestamp[t].values == ref.Timestamp.values).all()
    for name, fn in [(best["name"], "planB_selected"), ("B3 A3+1y+2y", "planB_all_windows")]:
        x = outs[name][t]
        pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"),
                      "Prediction": x / x.std() * 5e-4}).to_csv(f"submissions/submission_{fn}.csv", index=False)
        L.append(f"\nsubmission_{fn}.csv ← {name}")
    open("results/planb.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
