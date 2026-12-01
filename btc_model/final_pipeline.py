"""
最终方案：segment_A + v6 四成员等权 —— 端到端流水线（从零开始，只依赖 train.csv.zip / test.csv / sample_submission.csv）
==============================================================================================================

    python -m btc_model.final_pipeline          # 全部步骤（4 核约 1 小时）

步骤（notebook.ipynb 逐步调用同样的函数）：

1. ``prepare_data``      解压 train.csv.zip → data/train.csv
2. ``build_features``    156 个因果因子（base 87 + MTF 27 + HMM 4 + ES/VN 38）与 σ；HMM 只用 2018-01 → 2024-01 拟合
3. ``leakage_audit``     源码静态扫描 + 15 项未来篡改测试（5 个时点 × NaN / 随机噪声 / 截断）+ 确定性检查；
                         对 v6 的 30 个特征做同样的 15 项篡改测试
4. ``train_folds``       24 个 30 天验证折 + 测试折（第 24 折），每折训练截至该折开始前 1 小时；
                         A3 模型 lgb_esvn / cat_full / cat_esvn，各 3 个种子（0、1、2），样本时间衰减半衰期 365 天
   ``v6_predictions``    外部模型 v6（btc_model/v6/，原样收录）在同样 25 个折上的预测：每折用该折开始前最近 2 年训练
5. ``postprocess``       锁定配置（results/postproc_selected.json、results/segment_selected.json）：
                         4 个成员（A3 + v6）的 z 预测 → 因果标准化（除以上一个窗口的标准差）→ 等权平均 → 再因果标准化
                         → × min(Parkinson σ, 2 × 过去 30 天中位数)^3 → × 周末权重（walk-forward，λ = 1，
                         第 k 折只用第 0..k−1 折估计，前 6 折为 1；测试折用全部 24 折）
6. ``write_deliverables`` submission.csv（2,881 行，校验）与 model.pkl（测试折模型、标准化常数、权重、配置）

只使用训练期标签；不读取 test.csv 的收盘价来计算任何测试期收益或分数。
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                     # btc_model 的脚本使用相对路径

from btc_model import fresh_cv as FC              # noqa: E402
from btc_model.es_vn import es_vn_features, sigma as seg_sigma  # noqa: E402
from btc_model.features import base_features, fit_hmm, hmm_filter, load_ohlcv, mtf_features  # noqa: E402
from btc_model.postproc import causal_fold_norm, fold_corr, sigma_table  # noqa: E402

A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
MEMBERS = A3 + ["v6"]                              # 最终方案：A3 + v6 四成员等权
SEEDS = 3
V6_DIR = ROOT / "btc_model" / "v6"
MIN_HIST = 6                                       # 周末权重：至少 6 个历史折
SEL, CONF = range(6, 18), range(18, 24)            # 原设计的选择 / 确认折
FOLD_DIR = ROOT / "outputs" / "segment_A"
SUBMISSION = ROOT / "submission.csv"
MODEL_PKL = ROOT / "model.pkl"
CFG = json.load(open(ROOT / "results" / "postproc_selected.json"))
SEG = json.load(open(ROOT / "results" / "segment_selected.json"))


# ---------------------------------------------------------------------------
def prepare_data():
    if not (ROOT / "data" / "train.csv").exists():
        (ROOT / "data").mkdir(exist_ok=True)
        with zipfile.ZipFile(ROOT / "train.csv.zip") as z:
            z.extract("train.csv", ROOT / "data")
    print("data/train.csv 就绪")


def build_features():
    """156 个因子 + σ（缓存到 outputs/features_esvn.parquet）。"""
    d = FC.load()
    meta = {"Timestamp", "Target", "is_test", "sigma"}
    cols = [c for c in d.columns if c not in meta]
    assert len(cols) == 156, len(cols)
    sets = FC.feature_sets(cols)
    print(f"特征表 {d.shape}，训练行 {int((~d.is_test).sum()):,}，测试行 {int(d.is_test.sum()):,}")
    return d, sets


def leakage_audit(d, sets):
    from gemini_idea.leakage import future_tamper_test, static_scan
    issues = static_scan([ROOT / "btc_model" / "features.py", ROOT / "btc_model" / "es_vn.py"])
    print("静态扫描：", issues or "无")
    raw = load_ohlcv("data/train.csv", "test.csv")
    params = fit_hmm(raw[raw.Timestamp >= "2017-01-01"].reset_index(drop=True), fit_end=FC.HMM_FIT_END)

    def builder(x):
        x = x.reset_index(drop=True)
        b = base_features(x)
        out = pd.concat([b, mtf_features(x), hmm_filter(x, params), es_vn_features(x, b),
                         seg_sigma(x).rename("sigma")], axis=1).astype("float64")
        return out, list(out.columns)

    t0 = int(raw.Target.notna().sum())             # 第一根测试 K 线的行号
    cuts = sorted({t0 - 1, t0, t0 + 700, t0 + 1440, len(raw) - 50})
    tamper = future_tamper_test(raw.drop(columns=["Target"]), cuts, builder=builder)
    print("v6 特征（btc_model/v6/forecast.py）的未来篡改测试：")
    tamper_v6 = future_tamper_test(raw.drop(columns=["Target"]), cuts, builder=v6_features_builder)
    issues_v6 = static_scan([V6_DIR / "forecast.py"])
    print("v6 静态扫描：", issues_v6 or "无")

    # 确定性：同一份数据、同一种子训练两次 lgb_esvn（单种子），比较预测
    ts = d.Timestamp
    vs = FC.fold_start(23)
    tr = (d.Target.notna() & ~d.is_test & (ts < vs - FC.EMBARGO)).values
    va = ((ts >= vs) & (ts < vs + pd.Timedelta(days=FC.FOLD_DAYS))).values
    X = d[sets["base_esvn"]].values
    y = np.clip(d.Target.values[tr] / d.sigma.values[tr], -10, 10)
    w = FC.time_weights(ts[tr], vs)
    p1, p2 = (FC.fit_predict("lgb", X[tr], y, w, [X[va]], dict(iters=200, seeds=1))[0] for _ in range(2))
    diff = float(np.abs(p1 - p2).max())
    print(f"确定性：两次训练最大绝对差 {diff:.1e}（≤ 1e-12：{diff <= 1e-12}）")
    return dict(static=issues, tamper=tamper, max_diff=diff, tamper_v6=tamper_v6, static_v6=issues_v6)


def train_folds(d, sets):
    """A3 × 3 种子，第 0–24 折；第 24 折（测试）的模型保存到 outputs/segment_A/test_models.pkl。"""
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    spec = {m: (FC.MODELS[m][0], FC.MODELS[m][1], FC.MODELS[m][2], dict(FC.MODELS[m][3], seeds=SEEDS)) for m in A3}
    t0 = time.time()
    for k in range(FC.N_FOLDS + 1):
        path = FOLD_DIR / f"fold_{k:02d}.parquet"
        if path.exists():
            continue
        keep = {} if k == FC.N_FOLDS else None
        R = FC.run_fold(d, k, sets, spec, keep=keep)
        R[R.age == 0].to_parquet(path)
        if keep is not None:
            joblib.dump(keep, FOLD_DIR / "test_models.pkl")
        print(f"  fold {k} 完成，累计 {time.time() - t0:.0f}s", flush=True)


def _import_v6():
    if str(V6_DIR) not in sys.path:
        sys.path.insert(0, str(V6_DIR))
    import forecast, forecast_v4, forecast_v6       # noqa: E401  (btc_model/v6/，原样收录)
    return forecast, forecast_v4, forecast_v6


def v6_features_builder(x):
    """篡改测试用：v6 的 30 个特征 + 滚动波动率 scale。"""
    forecast, _, _ = _import_v6()
    frame, scale, _, _ = forecast.features(x.reset_index(drop=True))
    out = frame.astype("float64")
    out["scale"] = scale
    return out, list(out.columns)


def v6_predictions():
    """v6 在第 0–24 折上的预测（每折只用该折开始前的数据训练）；第 24 折的模型保存供 model.pkl 使用。"""
    path = FOLD_DIR / "v6_folds.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import copy
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    forecast, forecast_v4, forecast_v6 = _import_v6()

    captured = []

    class Recorded(HistGradientBoostingRegressor):  # 记录每次拟合后的模型，不改变训练行为
        def fit(self, X, y, sample_weight=None):
            out = super().fit(X, y, sample_weight=sample_weight)
            m = copy.deepcopy(self)
            m.__class__ = HistGradientBoostingRegressor  # 存成标准 sklearn 模型，便于 pickle / 加载
            captured.append(m)
            return out

    forecast_v4.HistGradientBoostingRegressor = Recorded
    forecast_v6.HistGradientBoostingRegressor = Recorded

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    bars = pd.concat([train.drop(columns="Target"), test], ignore_index=True)
    ts = pd.to_datetime(bars.Timestamp)
    frame, scale, signed, _ = forecast.features(bars)
    x = frame.to_numpy(dtype=float)
    reflected = x.copy()
    reflected[:, frame.columns.isin(signed)] *= -1
    target = train.Target.to_numpy()
    n = len(train)
    rows, t0 = [], time.time()
    with threadpool_limits(limits=4):
        for k in range(FC.N_FOLDS + 1):
            vs = FC.fold_start(k)
            stop = int(np.searchsorted(ts.values, np.datetime64(vs)))
            end = len(bars) if k == FC.N_FOLDS else stop + FC.FOLD_DAYS * 96
            assert ts[stop] == vs and (k == FC.N_FOLDS) == (stop == n)
            captured.clear()
            pred = forecast_v6.predict(x, reflected, scale, target, stop, end)["v6"]
            rows.append(pd.DataFrame({"fold": k, "Timestamp": ts[stop:end].values, "v6": pred}))
    joblib.dump(dict(models=list(captured), feature_columns=list(frame.columns), directional_columns=list(signed),
                     blend="0.5 × 原始 + 0.25 × 对称 + 0.25 × 列采样对称（forecast_v6.predict）"),
                FOLD_DIR / "v6_test_models.pkl")
    out = pd.concat(rows, ignore_index=True)
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    print(f"v6：25 折预测完成（{time.time() - t0:.0f}s）")
    return out


def postprocess(members=None, v6=None):
    """members 默认为 A3（历史实验脚本沿用）；最终方案传入 MEMBERS 与 v6 预测。"""
    members = A3 if members is None else members
    R = pd.concat([pd.read_parquet(p) for p in sorted(FOLD_DIR.glob("fold_*.parquet"))], ignore_index=True)
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    W = W.merge(R[R.model == A3[0]][["fold", "Timestamp", "y", "sigma"]], on=["fold", "Timestamp"])
    if "v6" in members and "v6" not in W.columns:
        W = W.merge(v6, on=["fold", "Timestamp"], how="left")
        assert W.v6.notna().all(), "v6 预测缺失"
        W["v6"] = W["v6"] / W["sigma"]                  # 与 cat_full 相同：收益空间预测 ÷ σ → z 空间
    W = W.sort_values(["fold", "Timestamp"]).reset_index(drop=True)
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    f = W.fold.values
    y = W.y.fillna(0).values                       # 测试折没有标签（不参与任何计算）
    assert CFG["combo"] == "A3" and CFG["h"] == 0 and CFG["clip"] is None

    norm_sd = {}                                    # 测试折使用的标准化常数（来自第 23 折）
    for m in members:
        norm_sd[m] = float(W.loc[f == FC.N_FOLDS - 1, m].std())
        W[m] = causal_fold_norm(W[m].values, f)
    zraw = W[members].mean(axis=1).values
    norm_sd["combo"] = float(zraw[f == FC.N_FOLDS - 1].std())
    z = causal_fold_norm(zraw, f)
    sg = np.minimum(W[CFG["sigma"]].values, CFG["cap"] * W[f"{CFG['sigma']}_med30"].values)
    x = z * sg ** CFG["p"]

    lam = SEG["lam"]
    assert SEG["dims"] == ["wkend"]
    wk = (W.Timestamp.dt.dayofweek >= 5).values
    seg = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
    overall = fold_corr(z, y, f)[:24]
    final = x.copy()
    weights = {}
    for k in range(FC.N_FOLDS + 1):
        rows = f == k
        ww = {False: 1.0, True: 1.0}
        if k >= MIN_HIST:
            for lv in (False, True):
                r = np.nanmean(seg[lv][:k]) / np.mean(overall[:k])
                ww[lv] = float(np.clip(1 + lam * (r - 1), 0.5, 2.0))
        final[rows] = x[rows] * np.where(wk[rows], ww[True], ww[False])
        weights[k] = ww

    rho = pd.DataFrame({"z 空间": fold_corr(z, y, f)[:24], "× σ^p": fold_corr(x, y, f)[:24],
                        "最终（+周末权重）": fold_corr(final, y, f)[:24]})
    return dict(W=W, f=f, final=final, rho=rho, weights=weights, norm_sd=norm_sd, members=members)


def cv_report(res, audit=None) -> str:
    rho = res["rho"]
    summ = lambda s: dict(sel_mean=s[list(SEL)].mean(), sel_std=s[list(SEL)].std(ddof=0),
                          sel_mms=s[list(SEL)].mean() - s[list(SEL)].std(ddof=0),
                          conf_mean=s[list(CONF)].mean(), all_mean=s.mean(), n_pos=int((s > 0).sum()))
    members = res.get("members", A3)
    L = [f"# 最终方案（{' + '.join(members)} 等权）—— 24 × 30 天新鲜度对齐验证", "",
         "每折训练截至该折开始前；第 6–17 折为原设计的选择集，第 18–23 折为确认集。", "",
         "| 阶段 | 第 6–17 折均值 | 标准差 | 均值−标准差 | 第 18–23 折均值 | 全 24 折均值 | 正折 |", "|---|---|---|---|---|---|---|"]
    for name in rho.columns:
        s = summ(rho[name])
        L.append(f"| {name} | {s['sel_mean']:+.4f} | {s['sel_std']:.4f} | {s['sel_mms']:+.4f} | "
                 f"{s['conf_mean']:+.4f} | {s['all_mean']:+.4f} | {s['n_pos']}/24 |")
    L += ["", "逐折（最终）：" + "，".join(f"F{k} {v:+.4f}" for k, v in rho["最终（+周末权重）"].items()), "",
          f"测试折周末权重：周末 ×{res['weights'][FC.N_FOLDS][True]:.3f}，工作日 ×{res['weights'][FC.N_FOLDS][False]:.3f}",
          "", "与 Row P 在同一套 5 × 90 天切分上的对比见 `results/final_cv_comparison.md`。", ""]
    if audit is not None:
        t = audit["tamper"]
        L += ["## 防泄露审计", "",
              f"- 未来篡改测试 {len(t)} 项：mismatched_cols 全为 0 = {bool((t.mismatched_cols == 0).all())}，"
              f"逐位一致 = {bool(t.identical.all())}，测试灵敏 = {bool(t.sensitive.all())}",
              f"- 静态扫描：{'；'.join(audit['static']) or '无'}（`.fit()` 为 HMM 在 2024-01 前训练数据上的拟合，"
              "`fillna(0.0)` 为 HMM 观测预热期的常数填充）",
              f"- 确定性：两次训练最大绝对差 {audit['max_diff']:.1e}"]
        if "tamper_v6" in audit:
            t6 = audit["tamper_v6"]
            L += [f"- v6 特征未来篡改测试 {len(t6)} 项：mismatched_cols 全为 0 = {bool((t6.mismatched_cols == 0).all())}，"
                  f"逐位一致 = {bool(t6.identical.all())}，测试灵敏 = {bool(t6.sensitive.all())}",
                  f"- v6 静态扫描（btc_model/v6/forecast.py）：{'；'.join(audit['static_v6']) or '无'}"
                  "（`.fit()` 为模型训练；`StandardScaler` 属于 forecast.py 中 v1 的 Ridge，只在训练窗口内拟合，v6 不使用；"
                  "`fillna(0)` 为常数填充）"]
        L.append("")
    (ROOT / "results" / "segment_A_final_cv.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def write_deliverables(res, d):
    W, f, final = res["W"], res["f"], res["final"]
    t = f == FC.N_FOLDS
    scale = 5e-4 / float(final[f == FC.N_FOLDS - 1].std())   # 因果缩放：用第 23 折输出的标准差（不影响 Pearson）
    pred = final[t] * scale
    sample = pd.read_csv(ROOT / "sample_submission.csv")
    assert t.sum() == len(sample) == 2881, "行数不是 2,881"
    assert (pd.to_datetime(sample.Timestamp).values == W.Timestamp[t].values).all(), "时间戳与 sample 不一致"
    sub = pd.DataFrame({"Timestamp": sample.Timestamp, "Prediction": pred})
    assert list(sub.columns) == list(sample.columns)
    assert np.isfinite(sub.Prediction).all() and sub.Prediction.std() > 0
    sub.to_csv(SUBMISSION, index=False)
    back = pd.read_csv(SUBMISSION)
    assert back.shape == sample.shape and (back.Timestamp == sample.Timestamp).all() and np.isfinite(back.Prediction).all()

    raw = load_ohlcv("data/train.csv")
    hmm = fit_hmm(raw[raw.Timestamp >= "2017-01-01"].reset_index(drop=True), fit_end=FC.HMM_FIT_END)
    models = joblib.load(FOLD_DIR / "test_models.pkl")
    members = res.get("members", A3)
    if "v6" in members:
        models["v6"] = joblib.load(FOLD_DIR / "v6_test_models.pkl")
    bundle = dict(
        pipeline="segment_A + v6（四成员等权）" if "v6" in members else "segment_A",
        models=models, hmm_params=hmm, feature_sets={m: models[m]["cols"] for m in A3},
        postproc=dict(combo=members, sigma=CFG["sigma"], cap=CFG["cap"], p=CFG["p"],
                      norm_sd_from_fold23=res["norm_sd"], weekend_weights=res["weights"][FC.N_FOLDS],
                      output_scale=scale),
        train=dict(train_start=FC.TRAIN_START, half_life_days=FC.HALF_LIFE_DAYS, embargo=str(FC.EMBARGO),
                   seeds=list(range(SEEDS))),
    )
    joblib.dump(bundle, MODEL_PKL, compress=3)
    print(f"submission.csv：{sub.shape}，std={sub.Prediction.std():.3e}；model.pkl：{MODEL_PKL.stat().st_size / 2**20:.1f} MB")
    return sub


def main():
    prepare_data()
    d, sets = build_features()
    audit = leakage_audit(d, sets)
    train_folds(d, sets)
    v6 = v6_predictions()
    res = postprocess(MEMBERS, v6)
    print(cv_report(res, audit))
    write_deliverables(res, d)


if __name__ == "__main__":
    main()
