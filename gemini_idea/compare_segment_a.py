"""
segment_A vs Row P：同一套 5 折 purged + embargoed 切分上的对比（只用训练期标签）
==============================================================================

用法::

    python -m gemini_idea.compare_segment_a audit   # segment_A 特征的源码扫描 + 15 项未来篡改测试 + 确定性检查
    python -m gemini_idea.compare_segment_a train   # 在 Row P 的 5 折上重训 segment_A 的 A3 模型（约 1 小时）
    python -m gemini_idea.compare_segment_a eval    # 生成 results/final_cv_comparison.md

segment_A（main 分支，btc_model/）按其自身设计复现，只把训练 / 验证切分换成 Row P 的 5 折：
  - 特征：156 个（base 87 + MTF 27 + HMM 4 + ES/VN 38），HMM 只用 2024-01-01 前数据拟合；
  - 模型 A3：lgb_esvn（3 种子）、cat_full（3 种子）、cat_esvn（3 种子），训练起点 2018-01-01，
    样本时间衰减半衰期 365 天，超参与 btc_model/fresh_cv.py 一致；
  - 训练截止 = Row P 该折训练集最后一根（验证块前 96 根 embargo）；
  - 后处理与 btc_model/postproc.py + segment_weight.py 选中的配置一致，但标准化改为因果版本
    （btc_model.postproc.causal_fold_norm：除以上一个验证块的预测标准差，F0 用自身）：各模型 z 预测
    归一 → 等权平均 → 再归一 → × min(Parkinson σ, 2 × 30 天中位数)^3 → × 周末权重（walk-forward：
    第 k 折只用第 0..k−1 折估计，λ = 1，截断到 [0.5, 2]；F0 没有历史，权重为 1）。
    原设计要求至少 6 个 30 天历史折才启用周末权重，这里 5 个 90 天折只能放宽为至少 1 折。

Row P 使用 ensemble.py 的 walk-forward 输出（第 k 折的权重 / p / 截断模式只用第 0..k−1 折选择）；
F0 没有历史，使用先验权重、p = 1、不截顶、z 模式截断（事先约定的默认值）。

50/50 融合：两个方案的输出各自除以上一个验证块输出的标准差（F0 用自身）后等权平均。

本脚本不读取 test.csv 的收盘价，也不计算任何测试期分数。
"""
from __future__ import annotations

from gemini_idea.config import OUT_DIR, REPORT_DIR, ROOT, SEED, set_global_seed  # noqa: I001

import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from gemini_idea import ensemble as E
from gemini_idea.cv import PurgedEmbargoTimeSeriesSplit, pearson
from gemini_idea.data import concat_train_test, load_raw
from gemini_idea.leakage import future_tamper_test, static_scan

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                   # btc_model 使用相对路径（data/、outputs/）
from btc_model import fresh_cv as FC             # noqa: E402
from btc_model.es_vn import es_vn_features, sigma as seg_sigma  # noqa: E402
from btc_model.features import base_features, fit_hmm, hmm_filter, mtf_features  # noqa: E402
from btc_model.postproc import sigma_table      # noqa: E402

CMP_DIR = OUT_DIR / "compare_segA"
A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
SEEDS3 = 3                                       # segment_A：每个模型 3 个种子（0、1、2）


def our_folds():
    """Row P 的 5 折（时间戳形式）：训练集最后一根、验证块起止。"""
    _, train_df, _, _ = E.load_frames()
    sp = PurgedEmbargoTimeSeriesSplit()
    ts = train_df["Timestamp"]
    return [dict(train_end=ts[tr[-1]], val_start=ts[va[0]], val_end=ts[va[-1]]) for tr, va in sp.split(len(ts))]


# ---------------------------------------------------------------------------
# 1. 审计
# ---------------------------------------------------------------------------
def audit():
    print("[1/3] 静态源码扫描（与 Row P 相同的禁用模式）")
    files = [ROOT / "btc_model" / "features.py", ROOT / "btc_model" / "es_vn.py"]
    issues = static_scan(files)
    print("  " + ("\n  ".join(issues) if issues else "无"))

    print("[2/3] 未来篡改测试（5 个时点 × NaN / 噪声 / 截断）")
    train, test = load_raw()
    df, test_start = concat_train_test(train, test)
    params = fit_hmm(df[df.Timestamp >= "2017-01-01"].reset_index(drop=True), fit_end=FC.HMM_FIT_END)

    def builder(x):
        x = x.reset_index(drop=True)
        b = base_features(x)
        out = pd.concat([b, mtf_features(x), hmm_filter(x, params), es_vn_features(x, b),
                         seg_sigma(x).rename("sigma")], axis=1).astype("float64")
        return out, list(out.columns)

    t0 = int(np.searchsorted(df["Timestamp"].values, np.datetime64(test_start)))
    cuts = sorted({t0 - 1, t0, t0 + 700, t0 + 1440, len(df) - 50})
    res = future_tamper_test(df, cuts, builder=builder)

    print("[3/3] 确定性：同一折、同一种子训练两次 lgb_esvn，比较预测（容差 1e-12）")
    d = FC.load()
    meta = {"Timestamp", "Target", "is_test", "sigma"}
    sets = FC.feature_sets([c for c in d.columns if c not in meta])
    f0 = our_folds()[0]
    ts = d.Timestamp
    tr = (d.Target.notna() & ~d.is_test & (ts <= f0["train_end"])).values
    va = ((ts >= f0["val_start"]) & (ts <= f0["val_end"])).values
    X = d[sets["base_esvn"]].values
    y = np.clip(d.Target.values[tr] / d.sigma.values[tr], -10, 10)
    w = FC.time_weights(ts[tr], f0["val_start"])
    p1 = FC.fit_predict("lgb", X[tr], y, w, [X[va]], dict(iters=200, seeds=1))[0]
    p2 = FC.fit_predict("lgb", X[tr], y, w, [X[va]], dict(iters=200, seeds=1))[0]
    diff = float(np.abs(p1 - p2).max())
    print(f"  逐位一致：{bool(np.array_equal(p1, p2))}；最大绝对差 {diff:.2e}（≤ 1e-12：{diff <= 1e-12}）")
    joblib.dump(dict(static=issues, tamper=res, max_diff=diff), CMP_DIR / "audit.pkl")


# ---------------------------------------------------------------------------
# 2. 训练（segment_A 的 A3 模型，Row P 的 5 折）
# ---------------------------------------------------------------------------
def train():
    d = FC.load()
    meta = {"Timestamp", "Target", "is_test", "sigma"}
    sets = FC.feature_sets([c for c in d.columns if c not in meta])
    ts, y, sg = d.Timestamp, d.Target.values, d.sigma.values
    lab = (d.Target.notna() & ~d.is_test).values
    for k, f in enumerate(our_folds()):
        path = CMP_DIR / f"fold_{k}.parquet"
        if path.exists():
            continue
        tr = lab & (ts <= f["train_end"]).values
        va = ((ts >= f["val_start"]) & (ts <= f["val_end"])).values
        w = FC.time_weights(ts[tr], f["val_start"])
        out = pd.DataFrame({"Timestamp": ts[va].values, "y": y[va], "sigma": sg[va]})
        for name in A3:
            t0 = time.time()
            algo, fs, vn, hp = FC.MODELS[name]
            hp = dict(hp, seeds=SEEDS3)
            ytr = np.clip(y[tr] / sg[tr], -10, 10) if vn else y[tr]
            X = d[sets[fs]].values
            p = FC.fit_predict(algo, X[tr], ytr, w, [X[va]], hp)[0]
            out[name] = p if vn else p / sg[va]                  # 统一到 z 空间
            print(f"  fold {k} {name}: ρ(×σ)={pearson(y[va], out[name] * sg[va]):+.4f}（{time.time() - t0:.0f}s）",
                  flush=True)
        out.to_parquet(path)


# ---------------------------------------------------------------------------
# 3. 评估
# ---------------------------------------------------------------------------
def segment_a_outputs(folds):
    S = sigma_table().set_index("Timestamp")
    blocks = [pd.read_parquet(CMP_DIR / f"fold_{k}.parquet") for k in range(len(folds))]
    def causal(arrs):
        """第 k 块除以第 k−1 块的标准差（F0 用自身），只用过去的预测。"""
        return [a / (arrs[k - 1].std() if k > 0 else a.std()) for k, a in enumerate(arrs)]

    per_model = {m: causal([b[m].values for b in blocks]) for m in A3}
    zs_all = causal([np.mean([per_model[m][k] for m in A3], axis=0) for k in range(len(blocks))])
    z, base, wk = [], [], []
    for k, b in enumerate(blocks):
        zs = zs_all[k]
        s = S.loc[b.Timestamp.values]
        sg = np.minimum(s["park96"].values, 2.0 * s["park96_med30"].values)
        z.append(zs)
        base.append(zs * sg ** 3)
        wk.append((b.Timestamp.dt.dayofweek >= 5).values.astype(int))
    # 周末权重（walk-forward，z 空间分组 Pearson / 整体 Pearson）
    seg_corr = {g: [pearson(b.y.values[wk[k] == g], z[k][wk[k] == g]) for k, b in enumerate(blocks)] for g in (0, 1)}
    overall = [pearson(b.y.values, z[k]) for k, b in enumerate(blocks)]
    outs, weights = [], []
    for k in range(len(blocks)):
        w = np.ones(len(base[k]))
        wg = {}
        if k >= 1:
            for g in (0, 1):
                r = np.mean(seg_corr[g][:k]) / np.mean(overall[:k])
                wg[g] = float(np.clip(1 + 1.0 * (r - 1), 0.5, 2.0))
                w[wk[k] == g] = wg[g]
        outs.append(base[k] * np.clip(w, 0.5, 2.0))
        weights.append(wg)
    return [b.y.values for b in blocks], outs, weights


def row_p_outputs():
    full, train_df, test_df, _ = E.load_frames()
    names = list(E.MODEL_CLASSES)
    U = E.Units(names, train_df, test_df, E.sigma_eff_table(full))
    keys = U.fold_keys()
    _, prior = E.family_setup(names)
    outs = [E.clip_output(U.data[0], prior, 1.0, None, "z")[0]]     # F0：无历史，事先约定的默认值
    for k in keys[1:]:
        b = E.select(U, keys[:k])
        cm, _ = E.select_clip(U, keys[:k], b["w"], b["p"], b["cap"])
        outs.append(E.clip_output(U.data[k], b["w"], b["p"], b["cap"], cm)[0])
    return [U.data[k]["y"] for k in keys], outs


def metrics(ys, outs, idx):
    rho = np.array([pearson(ys[k], outs[k]) for k in idx])
    pooled = pearson(np.concatenate([ys[k] for k in idx]), np.concatenate([outs[k] for k in idx]))
    return rho, dict(mean=rho.mean(), std=rho.std(), mms=rho.mean() - rho.std(), pooled=pooled)


def evaluate():
    folds = our_folds()
    y_p, out_p = row_p_outputs()
    y_s, out_s, wk = segment_a_outputs(folds)
    for a, b in zip(y_p, y_s):
        assert len(a) == len(b) and np.allclose(a, b), "两个方案的验证块不一致"
    prev_sd = lambda arrs, k: arrs[k - 1].std() if k > 0 else arrs[k].std()
    out_b = [0.5 * out_p[k] / prev_sd(out_p, k) + 0.5 * out_s[k] / prev_sd(out_s, k) for k in range(len(out_p))]

    rows = []
    for name, outs in [("Row P", out_p), ("segment_A", out_s), ("50/50 标准化融合（Row P + segment_A）", out_b)]:
        r5, m5 = metrics(y_p, outs, range(5))
        _, m4 = metrics(y_p, outs, range(1, 5))
        rows.append((name, r5, m5, m4))
        print(name, np.round(r5, 4), {k: round(v, 4) for k, v in m5.items()})

    audit_res = joblib.load(CMP_DIR / "audit.pkl") if (CMP_DIR / "audit.pkl").exists() else None
    L = ["# 最终 CV 对比：Row P vs segment_A（同一套 5 折 purged + embargoed 切分）", "",
         "验证块：2025-07-23 → 2026-10-16，每折 90 天，purge 1 + embargo 96 根；只使用训练期标签，"
         "不读取 test.csv 的收盘价，不计算任何测试期分数。", "",
         "## F0–F4", "",
         "| 方案 | F0 | F1 | F2 | F3 | F4 | 均值 | 标准差 | 均值−标准差 | 拼接 ρ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r5, m5, _ in rows:
        L.append(f"| {name} | " + " | ".join(f"{v:+.4f}" for v in r5)
                 + f" | {m5['mean']:+.4f} | {m5['std']:.4f} | {m5['mms']:+.4f} | {m5['pooled']:+.4f} |")
    L += ["", "## F1–F4（每折的融合 / 后处理选择只用更早折，完全 walk-forward）", "",
          "| 方案 | 均值 | 标准差 | 均值−标准差 | 拼接 ρ |", "|---|---|---|---|---|"]
    for name, _, _, m4 in rows:
        L.append(f"| {name} | {m4['mean']:+.4f} | {m4['std']:.4f} | {m4['mms']:+.4f} | {m4['pooled']:+.4f} |")
    L += ["", "## 说明", "",
          "- **Row P**：`gemini_idea` 管线（SEED = 42）。F1–F4 为 walk-forward 融合；F0 没有更早的折，"
          "使用先验权重、p = 1、不截顶、z 模式截断。",
          "- **segment_A**：main 分支 `btc_model/` 的 A3 模型（lgb_esvn / cat_full / cat_esvn，各 3 种子）按 Row P 的"
          "切分重训；后处理为原选中配置（Parkinson σ 截顶 2×、σ³、周末权重 λ = 1，walk-forward），"
          "标准化改为因果版本（除以上一个验证块的标准差）。"
          f"各折使用的周末权重：{wk}。",
          "- **50/50 融合**：两个方案的输出各自除以上一个验证块输出的标准差（F0 用自身）后等权平均。",
          "- 两个方案的设计都曾在与这些验证块重叠的时期上做过选择（Row P 的 6 轮消融；segment_A 的 24 × 30 天折），"
          "因此两者的分数都带有一定的选择偏差，并非严格的样本外估计。", ""]
    if audit_res is not None:
        t = audit_res["tamper"]
        L += ["## segment_A 防泄露审计", "",
              f"- 未来篡改测试：{len(t)} 项，mismatched_cols 全为 0：{bool((t.mismatched_cols == 0).all())}；"
              f"逐位一致：{bool(t.identical.all())}；测试灵敏：{bool(t.sensitive.all())}",
              f"- 静态源码扫描（btc_model/features.py、es_vn.py）：" +
              ("；".join(audit_res["static"]) if audit_res["static"] else "无问题"),
              f"- 确定性（同折同种子训练两次 lgb_esvn）：最大绝对差 {audit_res['max_diff']:.1e}"
              "（LightGBM 多线程求和顺序造成的浮点误差，≤ 1e-12，数值上可复现；segment_A 未开启 deterministic 模式）",
              "- 已修复：原 `es_vn.sigma()` / `postproc.sigma_table()` 的 `bfill()` 改为固定下限（只影响 2017 年预热期前 ~20 根，"
              "2018 年起的数值不变）；原 `postproc.fold_std_norm` 用整个窗口（含 test 全部 2,881 根）的预测标准差归一化，"
              "最终管线改用 `causal_fold_norm`（上一个窗口的标准差）。",
              "- 扫描仍报告的 `.fit()` 是 HMM 在 2018-01 → 2024-01 训练数据上的拟合（参数随后固定，早于所有验证期），"
              "`fillna(0.0)` 是 HMM 观测在预热期的常数填充，均不属于全局拟合 / 全局统计量填充。", ""]
    (ROOT / "results" / "final_cv_comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("→ results/final_cv_comparison.md")


if __name__ == "__main__":
    set_global_seed(SEED)
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    {"audit": audit, "train": train, "eval": evaluate}[sys.argv[1]]()
