"""方案 A：分组可靠性加权。

最终预测 = 基础预测 (postproc_selected 配置) × w(分组)。
分组（事先固定，阈值固定且因果）：
  hour   : UTC 00-06 / 06-12 / 12-18 / 18-24
  wkend  : 周末 / 工作日
  trend  : 1 天收益 / (σ·√96) < -0.5 / 中间 / > 0.5
  volume : volz_96 < -0.43 / 中间 / > 0.43   (标准正态三分位)
权重估计（walk-forward）：验证第 k 折时只用第 0..k-1 折的样本外预测：
  r_s = 组内各折 Pearson 均值 / 各折整体 Pearson 均值，w_s = clip(1 + λ (r_s − 1), 0.5, 2)
  多个维度相乘后再截到 [0.5, 2]。前 MIN_HIST 折没有足够历史，w = 1。
选择：第 6–17 折 mean−std；确认：第 18–23 折；测试期（第 24 折）用全部 24 折估计权重。
"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.postproc import load_preds, sigma_table, fold_corr, fold_std_norm, COMBOS

MIN_HIST = 6
SEL = range(6, 18)
CONF = range(18, 24)
LAMBDAS = [0.25, 0.5, 0.75, 1.0]
DIMS = ["hour", "wkend", "trend", "volume"]
SUBSETS = [[d] for d in DIMS] + [["hour", "wkend"], DIMS]


def segments(W):
    h = W.Timestamp.dt.hour
    zr = W.ret_96 / (W.sigma * np.sqrt(96))
    return pd.DataFrame({
        "hour": (h // 6).astype(int),
        "wkend": (W.Timestamp.dt.dayofweek >= 5).astype(int),
        "trend": np.digitize(zr.fillna(0), [-0.5, 0.5]),
        "volume": np.digitize(W.volz_96.fillna(0), [-0.43, 0.43]),
    })


def main():
    cfg = json.load(open("results/postproc_selected.json"))
    W, _ = load_preds()
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    F = pd.read_parquet("outputs/features_esvn.parquet", columns=["Timestamp", "ret_96", "volz_96", "sigma"])
    W = W.merge(F, on="Timestamp", how="left")
    f = W.fold.values
    y = W.y.fillna(0).values
    for m in COMBOS["all5"]:
        W[m] = fold_std_norm(W[m].values, f)
    z = fold_std_norm(W[COMBOS[cfg["combo"]]].mean(axis=1).values, f)
    sg = W[cfg["sigma"]].values
    if cfg["cap"] is not None:
        sg = np.minimum(sg, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values)
    base = z * sg ** cfg["p"]
    G = segments(W)

    # 各折、各组的 z 空间 Pearson（只在验证折 0..23 上有意义）
    seg_corr = {}
    for d in DIMS:
        for lv in sorted(G[d].unique()):
            m = (G[d] == lv).values
            seg_corr[(d, lv)] = fold_corr(z[m], y[m], f[m])[:24]
    overall = fold_corr(z, y, f)[:24]

    def weights(dims, lam, k):
        """用第 0..k-1 折估计的权重，作用于第 k 折的行。"""
        rows = f == k
        w = np.ones(rows.sum())
        if k < MIN_HIST:
            return w
        for d in dims:
            g = G[d].values[rows]
            for lv in np.unique(g):
                r = np.nanmean(seg_corr[(d, lv)][:k]) / np.mean(overall[:k])
                w[g == lv] *= np.clip(1 + lam * (r - 1), 0.5, 2.0)
        return np.clip(w, 0.5, 2.0)

    def apply(dims, lam):
        out = base.copy()
        for k in range(25):
            out[f == k] = base[f == k] * weights(dims, lam, k)
        return out

    def summ(pr):
        s, c = pr[list(SEL)], pr[list(CONF)]
        return dict(sel_mean=s.mean(), sel_std=s.std(), sel_mms=s.mean() - s.std(), sel_pos=int((s > 0).sum()),
                    conf_mean=c.mean(), conf_pos=int((c > 0).sum()))

    b = summ(fold_corr(base, y, f))
    rows = [dict(dims="(基础，无分组加权)", lam=0.0, **b, d_sel=0.0, d_conf=0.0, win_sel=0, win_conf=0)]
    pb = fold_corr(base, y, f)
    outs = {}
    for dims in SUBSETS:
        for lam in LAMBDAS:
            x = apply(dims, lam)
            pr = fold_corr(x, y, f)
            s = summ(pr)
            rows.append(dict(dims="+".join(dims), lam=lam, **s, d_sel=s["sel_mean"] - b["sel_mean"],
                             d_conf=s["conf_mean"] - b["conf_mean"],
                             win_sel=int((pr[list(SEL)] > pb[list(SEL)]).sum()),
                             win_conf=int((pr[list(CONF)] > pb[list(CONF)]).sum())))
            outs[("+".join(dims), lam)] = x
    tab = pd.DataFrame(rows)
    tab.to_csv("results/segment_weight_grid.csv", index=False)
    cand = tab.iloc[1:].sort_values("sel_mms", ascending=False)
    best = cand.iloc[0]

    # 测试期权重（用全部 24 折估计）
    dims, lam = best.dims.split("+"), best.lam
    t = f == 24
    final = outs[(best.dims, lam)][t]
    ref = pd.read_csv("sample_submission.csv", parse_dates=["Timestamp"])
    assert len(final) == len(ref) and (W.Timestamp[t].values == ref.Timestamp.values).all()
    pd.DataFrame({"Timestamp": ref.Timestamp.dt.strftime("%Y-%m-%d %H:%M:%S"),
                  "Prediction": final / final.std() * 5e-4}).to_csv("submissions/submission_segment_A.csv", index=False)

    # 最终权重表（全部 24 折估计，λ 已应用）
    wt = []
    for d in dims:
        for lv in sorted(G[d].unique()):
            r = np.nanmean(seg_corr[(d, lv)]) / np.mean(overall)
            wt.append(f"| {d} | {lv} | {r:.2f} | {np.clip(1 + lam * (r - 1), 0.5, 2):.2f} |")
    labels = {"hour": "0=00-06, 1=06-12, 2=12-18, 3=18-24 UTC", "wkend": "1=周末", "trend": "0=跌, 1=平, 2=涨",
              "volume": "0=低量, 1=中量, 2=高量"}
    L = ["# 方案 A：分组可靠性加权（walk-forward）", "",
         f"基础预测 = postproc_selected（{cfg['combo']}, σ={cfg['sigma']}, 截顶 {cfg['cap']}, p={cfg['p']}）。",
         "权重只用之前折的样本外预测估计；选择集 = 第 6–17 折，确认集 = 第 18–23 折。", "",
         "| 维度 | λ | 选择 mean | std | mean−std | 正折 | Δ选择 | 选择胜折 | 确认 mean | Δ确认 | 确认胜折 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in [tab.iloc[0]] + [r for _, r in cand.iterrows()]:
        L.append(f"| {r.dims} | {r.lam} | {r.sel_mean:+.4f} | {r.sel_std:.4f} | {r.sel_mms:+.4f} | {r.sel_pos}/12 | "
                 f"{r.d_sel:+.4f} | {r.win_sel}/12 | {r.conf_mean:+.4f} | {r.d_conf:+.4f} | {r.win_conf}/6 |")
    L += ["", f"**选中：{best.dims}，λ={lam}**", "", "测试期使用的权重（全部 24 折估计）：", "",
          "| 维度 | 组 | 可靠性比 r | 权重 w |", "|---|---|---|---|"] + wt
    L += ["", "组编号：" + "；".join(f"{d}: {labels[d]}" for d in dims)]
    open("results/segment_weight.md", "w").write("\n".join(L) + "\n")
    json.dump(dict(dims=dims, lam=float(lam)), open("results/segment_selected.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
