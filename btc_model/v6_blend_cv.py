"""
segment_A + v6 融合 —— segment_A 24 × 30 天验证上的 CV 实验（只用训练期标签）
==========================================================================

    python -m btc_model.v6_blend_cv v6 <v6 源码目录>   # 用 v6 源码在 segment_A 的 24 折 + 测试折上生成预测
    python -m btc_model.v6_blend_cv eval              # 3 个方案比较 → results/v6_blend_cv.md

v6（forecast_v6.py）：30 个波动率归一化特征，最近 2 年训练的小型 HistGradientBoosting，
0.5 × 原始 + 0.25 × 方向对称 + 0.25 × 列采样方向对称，输出 × 滚动波动率。每折只用该折开始前的数据训练
（v6 自身 purge 1 行），预测该折的 30 天；测试折用测试期开始前的数据训练。

方案（事先约定）：
  - 基线：当前提交（segment_A A3，σ³，周末权重）。
  - 四成员等权：v6 的预测换算到 z 空间（除以 segment_A 的 σ）后作为第 4 个成员，与 A3 等权平均；
    之后的因果标准化、σ³、周末权重不变。
  - 输出层加权：segment_A 最终输出与 v6 输出各自除以上一折的标准差，按 (1 − w, w) 加权；
    w ∈ {0, 0.1, …, 0.5}，第 k 折的 w 只用第 0..k−1 折的平均 Pearson 选择（前 6 折 w = 0，测试折用全部 24 折）。
采用规则：第 6–17 折 mean−std **和** 第 18–23 折 mean 都优于基线。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import btc_model.final_pipeline as P               # noqa: E402
from btc_model import fresh_cv as FC                # noqa: E402
from btc_model.postproc import fold_corr            # noqa: E402

BASE_DIR = ROOT / "outputs" / "segment_A"
V6_PRED = ROOT / "outputs" / "v6_folds.parquet"
MEMBER_DIR = ROOT / "outputs" / "segment_A_plus_v6"
W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
MIN_HIST = 6


def run_v6(src: str):
    """用 v6 源码在 segment_A 的折上生成预测。src = 含 forecast.py / forecast_v4.py / forecast_v6.py 的目录。"""
    sys.path.insert(0, str(Path(src).resolve()))
    from threadpoolctl import threadpool_limits
    from forecast import features, read_data          # noqa: E402  (v6 源码)
    from forecast_v6 import predict                   # noqa: E402

    data_dir = ROOT / "outputs" / "v6_data"            # read_data 需要 train / test / sample 三个文件在同一目录
    data_dir.mkdir(parents=True, exist_ok=True)
    P.prepare_data()
    for name, path in [("train.csv", ROOT / "data" / "train.csv"), ("test.csv", ROOT / "test.csv"),
                       ("sample_submission.csv", ROOT / "sample_submission.csv")]:
        if not (data_dir / name).exists():
            shutil.copy(path, data_dir / name)
    train, test, _ = read_data(data_dir)
    bars = pd.concat([train.drop(columns="Target"), test], ignore_index=True)
    ts = pd.to_datetime(bars.Timestamp)
    frame, scale, signed, _ = features(bars)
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
            pred = predict(x, reflected, scale, target, stop, end)["v6"]
            rows.append(pd.DataFrame({"fold": k, "Timestamp": ts[stop:end].values, "v6": pred}))
            print(f"  v6 fold {k}: {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(V6_PRED)
    return out


def _metrics(s):
    sel, conf = s[list(P.SEL)], s[list(P.CONF)]
    return dict(sel_mean=sel.mean(), sel_std=sel.std(ddof=0), sel_mms=sel.mean() - sel.std(ddof=0),
                conf_mean=conf.mean(), all_mean=s.mean(), n_pos=int((s > 0).sum()))


def baseline():
    P.FOLD_DIR, P.A3 = BASE_DIR, ["lgb_esvn", "cat_full", "cat_esvn"]
    P.CFG = json.load(open(ROOT / "results" / "postproc_selected.json"))
    return P.postprocess()


def four_members(v6):
    """v6 作为第 4 个成员（z 空间 = v6 预测 / segment_A 的 σ）。"""
    MEMBER_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(BASE_DIR.glob("fold_*.parquet")):
        R = pd.read_parquet(f)
        k = int(R.fold.iloc[0])
        base = R[R.model == "lgb_esvn"][["Timestamp", "sigma", "y", "fold", "age"]]
        v = v6[v6.fold == k][["Timestamp", "v6"]]
        add = base.merge(v, on="Timestamp", how="left")
        assert add.v6.notna().all(), f"fold {k}: v6 预测缺失"
        add = add.assign(model="v6", pred_z=add.v6 / add.sigma).drop(columns="v6")
        pd.concat([R, add[R.columns]], ignore_index=True).to_parquet(MEMBER_DIR / f.name)
    P.FOLD_DIR, P.A3 = MEMBER_DIR, ["lgb_esvn", "cat_full", "cat_esvn", "v6"]
    return P.postprocess()


def output_blend(base_res, v6):
    W, f, final = base_res["W"], base_res["f"], base_res["final"]
    key = pd.DataFrame({"fold": f, "Timestamp": W.Timestamp.values})
    v = key.merge(v6, on=["fold", "Timestamp"], how="left").v6.values
    assert np.isfinite(v).all()
    y = W.y.fillna(0).values

    def causal(a):
        sd = pd.Series(a).groupby(f).std()
        return a / pd.Series(f).map(sd.shift(1).fillna(sd)).values

    a, b = causal(final), causal(v)
    rho = {w: fold_corr((1 - w) * a + w * b, y, f)[:24] for w in W_GRID}
    out, chosen = np.empty_like(a), {}
    for k in range(FC.N_FOLDS + 1):
        w = 0.0 if k < MIN_HIST else max(W_GRID, key=lambda w: np.mean(rho[w][:k]))
        chosen[k] = w
        m = f == k
        out[m] = (1 - w) * a[m] + w * b[m]
    return pd.Series(fold_corr(out, y, f)[:24]), chosen


def evaluate():
    v6 = pd.read_parquet(V6_PRED)
    base = baseline()
    s0 = base["rho"]["最终（+周末权重）"]
    mem = four_members(v6)
    s1 = mem["rho"]["最终（+周末权重）"]
    s2, chosen = output_blend(base, v6)
    res = {"基线（当前提交）": s0, "四成员等权（A3 + v6）": s1, "输出层加权（walk-forward）": s2}

    # v6 自身（× σ¹ 原样输出）在同一折上的 Pearson，作参考
    key = pd.DataFrame({"fold": base["f"], "Timestamp": base["W"].Timestamp.values})
    vv = key.merge(v6, on=["fold", "Timestamp"]).v6.values
    res_v6 = pd.Series(fold_corr(vv, base["W"].y.fillna(0).values, base["f"])[:24])

    b = _metrics(s0)
    L = ["# segment_A + v6 融合（segment_A 24 × 30 天验证，只用训练期标签）", "",
         "采用规则（事先约定）：第 6–17 折 mean−std **和** 第 18–23 折 mean 都优于基线。", "",
         "| 方案 | 第 6–17 折均值 | 标准差 | 均值−标准差 | 第 18–23 折均值 | 全 24 折均值 | 正折 | 是否满足采用规则 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, s in list(res.items()) + [("（参考）v6 单独", res_v6)]:
        m = _metrics(s)
        if name.startswith("基线"):
            adopt = "—（基线）"
        elif name.startswith("（参考）"):
            adopt = "—"
        else:
            adopt = "是" if (m["sel_mms"] > b["sel_mms"] and m["conf_mean"] > b["conf_mean"]) else "否"
        L.append(f"| {name} | {m['sel_mean']:+.4f} | {m['sel_std']:.4f} | {m['sel_mms']:+.4f} | {m['conf_mean']:+.4f} | "
                 f"{m['all_mean']:+.4f} | {m['n_pos']}/24 | {adopt} |")
    corr = np.corrcoef(base["final"], key.merge(v6, on=["fold", "Timestamp"]).v6.values)[0, 1]
    L += ["", f"输出层加权每折选中的 v6 权重：{chosen}", "",
          f"segment_A 最终输出与 v6 输出的整体相关系数（24 折 + 测试折）：{corr:.3f}", "",
          "## 逐折 Pearson", "",
          pd.DataFrame({**res, "v6 单独": res_v6}).round(4).to_markdown(), ""]
    (ROOT / "results" / "v6_blend_cv.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:10]))


if __name__ == "__main__":
    np.random.seed(42)
    if sys.argv[1] == "v6":
        run_v6(sys.argv[2])
    else:
        evaluate()
