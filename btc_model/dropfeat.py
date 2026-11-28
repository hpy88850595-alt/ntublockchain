"""删因子实验评估。

D0 = 当前因子（outputs/fresh 中 A3 三模型，CatBoost 1 个种子）
D1 = 删 HMM(4) + 自相关/偏度/峰度(4) + zero_vol_96
D2 = D1 + ret_672, zret_672
三个变体种子设置相同，走相同流水线：z 归一等权 → park96 截顶 2× → p=3 → 周末权重（walk-forward，用该变体自己的样本外预测估计）。
规则：第 6–17 折 mean−std 最高且高于 D0 才采用；第 18–23 折确认；测试期只做事后评估。
"""
import glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.postproc import sigma_table, fold_corr, fold_std_norm
from btc_model.segment_weight import MIN_HIST, SEL, CONF

A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
VARIANTS = {"D0 当前": "fresh", "D1 删HMM/高阶矩/零量": "fresh_D1", "D2 D1+删7天收益": "fresh_D2"}


def load(dirname):
    R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"outputs/{dirname}/fold_*.parquet"))])
    R = R[(R.age == 0) & R.model.isin(A3)]
    assert R.fold.nunique() == 25, dirname
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    return W.merge(R[R.model == "lgb_esvn"][["fold", "Timestamp", "y"]], on=["fold", "Timestamp"])


def main():
    cfg = json.load(open("results/postproc_selected.json"))
    seg = json.load(open("results/segment_selected.json"))
    S = sigma_table()
    out, L = {}, []
    rows = []
    for name, dname in VARIANTS.items():
        if len(glob.glob(f"outputs/{dname}/fold_*.parquet")) < 25:
            print(f"跳过 {name}：{dname} 未完成")
            continue
        W = load(dname).sort_values(["fold", "Timestamp"]).reset_index(drop=True).merge(S, on="Timestamp", how="left")
        f, y = W.fold.values, W.y.fillna(0).values
        for m in A3:
            W[m] = fold_std_norm(W[m].values, f)
        z = fold_std_norm(W[A3].mean(axis=1).values, f)
        sg = np.minimum(W[cfg["sigma"]].values, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values) ** cfg["p"]
        x = z * sg
        wk = (W.Timestamp.dt.dayofweek >= 5).values
        sc = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
        ov = fold_corr(z, y, f)[:24]
        for k in range(MIN_HIST, 25):
            r_ = f == k
            w = np.ones(r_.sum())
            for lv in (False, True):
                r = np.nanmean(sc[lv][:k]) / np.mean(ov[:k])
                w[wk[r_] == lv] = np.clip(1 + seg["lam"] * (r - 1), 0.5, 2.0)
            x[r_] = x[r_] * np.clip(w, 0.5, 2.0)
        pr = fold_corr(x, y, f)
        single = {m: fold_corr(W[m].values, y, f) for m in A3}
        out[name] = dict(pr=pr, pz=fold_corr(z, y, f), x=x, W=W, single=single)

    p0 = out["D0 当前"]["pr"]
    L += ["# 删因子实验", "",
          "D1 删 9 个：hmm_p0/p1/p2/state_exp, autocorr_96/672, skew_96, kurt_96, zero_vol_96；D2 再删 ret_672, zret_672。",
          "三个变体种子设置相同（lgb 3 种子、CatBoost 1 种子），流水线与最终提交相同。", "",
          "## 最终流水线", "",
          "| 变体 | 选择 mean | std | mean−std | 胜 D0 折数 | 确认 mean | 胜 D0 折数 | 全 24 折 mean | z 空间 选择 / 确认 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, o in out.items():
        pr, pz = o["pr"], o["pz"]
        s, c = pr[list(SEL)], pr[list(CONF)]
        r = dict(name=name, sel_mms=s.mean() - s.std())
        rows.append(r)
        L.append(f"| {name} | {s.mean():+.4f} | {s.std():.4f} | {s.mean()-s.std():+.4f} | {int((s > p0[list(SEL)]).sum())}/12 | "
                 f"{c.mean():+.4f} | {int((c > p0[list(CONF)]).sum())}/6 | {pr[:24].mean():+.4f} | "
                 f"{pz[list(SEL)].mean():+.4f} / {pz[list(CONF)].mean():+.4f} |")
    L += ["", "## 单模型（z 空间，选择 / 确认）", "", "| 模型 | " + " | ".join(out) + " |", "|---" * (len(out) + 1) + "|"]
    for m in A3:
        L.append(f"| {m} | " + " | ".join(f"{o['single'][m][list(SEL)].mean():+.4f} / {o['single'][m][list(CONF)].mean():+.4f}"
                                          for o in out.values()) + " |")
    tab = pd.DataFrame(rows).sort_values("sel_mms", ascending=False)
    best = tab.iloc[0]["name"]
    adopt = best != "D0 当前" and tab.iloc[0].sel_mms > tab.set_index("name").loc["D0 当前", "sel_mms"]
    L += ["", f"**选择集 mean−std 最高：{best}** → " + ("采用" if adopt else "不采用，保持当前因子")]

    ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
    for name, tag in [("D1 删HMM/高阶矩/零量", "drop_D1"), ("D2 D1+删7天收益", "drop_D2")]:
        if name not in out:
            continue
        o = out[name]
        t = o["W"].fold.values == 24
        assert t.sum() == len(ref) and (o["W"].Timestamp[t].values == ref.Timestamp.values).all()
        x = o["x"][t]
        pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"),
                      "Prediction": x / x.std() * 5e-4}).to_csv(f"submissions/submission_{tag}.csv", index=False)
    L.append("\n已生成 submission_drop_D1.csv、submission_drop_D2.csv（CatBoost 1 种子版本，仅供对比）。")
    open("results/dropfeat.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
