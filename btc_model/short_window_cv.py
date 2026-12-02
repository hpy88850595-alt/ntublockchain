"""
短窗口稳健性实验（在 A3 基础上，只用训练期 CV）
==============================================

    python -m btc_model.short_window_cv base    # A3 基线：24 个验证折 + 测试折（= final_pipeline.train_folds）
    python -m btc_model.short_window_cv mh      # Exp 3：多周期平滑训练目标，重训 24 个验证折（加 --test 同时训练测试折）
    python -m btc_model.short_window_cv audit   # 15 项未来篡改测试（特征未改动，复核）
    python -m btc_model.short_window_cv eval    # 全部变体比较 → results/short_window_cv.md

变体
----
- Baseline A3：各成员 z 预测除以**上一个 30 天窗口**的标准差 → 等权 → 再同样标准化 → × σ_eff^3 → × 周末权重。
- Exp 1（672 / 960）：标准化改为**按根滚动**——第 t 根除以第 t−W … t−1 根预测的标准差（shift(1)，只用更早的预测）。
  第 0 折开头不足 W/2 根历史的部分退化为第 0 折自身的标准差（只影响第 0 折，不在选择集 / 确认集内）。
- Exp 2（p = 0.5 / 0.7；p = 1.0 作参照）：σ_eff 的幂次。
- Exp 3：训练标签 y = 0.70·r(t→t+1) + 0.20·r(t→t+2) + 0.10·r(t→t+4)，由训练集 Target 逐根累加得到；
  特征 X 不变。每折训练集截止于验证起点前 1 小时（4 根），r(t→t+4) 需要的未来 4 根全部落在训练期内，
  不会跨入验证期或测试期。验证评分仍用原始单步 Target。

评估
----
- 24 折：选择集第 6–17 折、确认集第 18–23 折的均值 / 标准差 / 均值−标准差。
- 15 天切片：每个 30 天验证折切成前后两半（各 1,440 根），共 48 个无重叠切片；报告均值、最差值、25% 分位数，
  以及相对 A3 的逐切片配对差 t 值。

采用规则（事先约定）：选择集 mean−std ≥ A3，确认集 mean−std ≥ A3，15 天切片均值与 25% 分位数都高于 A3，
且配对 t ≥ 2。多个变体通过时取选择集 mean−std 最高者；否则保留 A3。

不读取 test.csv 的收盘价，不计算任何测试期收益或分数。
"""
from __future__ import annotations

import json
import os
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
from btc_model.postproc import fold_corr, sigma_table  # noqa: E402

BASE_DIR = ROOT / "outputs" / "segment_A"
MH_DIR = ROOT / "outputs" / "segment_A_mh"
A3 = P.A3
SLICE = 1440
MH_W = (0.70, 0.20, 0.10)                            # r(t→t+1), r(t→t+2), r(t→t+4)


# ---------------------------------------------------------------------------
# Exp 3：多周期平滑训练目标
# ---------------------------------------------------------------------------
def multi_horizon_target(target: np.ndarray) -> np.ndarray:
    """y_t = 0.7·T_t + 0.2·(T_t + T_{t+1}) + 0.1·(T_t + … + T_{t+3})，T_t = ln(C_{t+1}/C_t)。

    只用于训练标签（标签本身就是未来收益）。行必须按时间连续排列；任一所需 T 缺失则为 NaN。
    """
    T = np.asarray(target, dtype="float64")
    n = len(T)
    nxt = lambda k: np.concatenate([T[k:], np.full(k, np.nan)])   # T_{t+k}
    r2 = T + nxt(1)
    r4 = T + nxt(1) + nxt(2) + nxt(3)
    return MH_W[0] * T + MH_W[1] * r2 + MH_W[2] * r4


def train_mh(include_test: bool = False):
    """include_test：同时训练测试折（第 24 折，训练截至测试期开始前 1 小时）。"""
    P.prepare_data()
    d, sets = P.build_features()
    ts = d.Timestamp
    assert (ts.diff().dropna() == pd.Timedelta("15min")).all(), "行不连续，无法逐根累加目标"
    y, sg = d.Target.values, d.sigma.values
    ymh = multi_horizon_target(np.where(d.is_test.values, np.nan, y))   # 测试期标签为 NaN，不会被用到
    lab = (d.Target.notna() & ~d.is_test).values & np.isfinite(ymh)
    MH_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k in range(FC.N_FOLDS + (1 if include_test else 0)):
        path = MH_DIR / f"fold_{k:02d}.parquet"
        if path.exists():
            continue
        vs = FC.fold_start(k)
        tr = lab & (ts < vs - FC.EMBARGO).values
        # 标签窗口检查：训练行 t 用到 T_{t..t+3}，最后一个训练行 + 4 根必须早于验证起点
        assert ts[np.where(tr)[0].max()] + pd.Timedelta("60min") < vs
        va = d.is_test.values if k == FC.N_FOLDS else ((ts >= vs) & (ts < vs + pd.Timedelta(days=FC.FOLD_DAYS))).values
        w = FC.time_weights(ts[tr], vs)
        rows = []
        for name in A3:
            algo, fs, vn, hp = FC.MODELS[name]
            hp = dict(hp, seeds=P.SEEDS)
            X = d[sets[fs]].values
            ytr = np.clip(ymh[tr] / sg[tr], -10, 10) if vn else ymh[tr]
            pred = FC.fit_predict(algo, X[tr], ytr, w, [X[va]], hp)[0]
            pz = pred if vn else pred / sg[va]
            rows.append(pd.DataFrame({"model": name, "fold": k, "age": 0, "Timestamp": ts[va].values,
                                      "pred_z": pz, "sigma": sg[va], "y": y[va]}))   # 评分用原始单步 Target
        pd.concat(rows, ignore_index=True).to_parquet(path)
        print(f"  mh fold {k} 完成，累计 {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# 后处理（可配置）
# ---------------------------------------------------------------------------
def rolling_causal_norm(v: np.ndarray, f: np.ndarray, window: int) -> np.ndarray:
    """第 t 根除以第 t−W … t−1 根的标准差（shift(1)）；行按时间排列、跨折连续。"""
    s = pd.Series(v)
    sd = s.rolling(window, min_periods=window // 2).std().shift(1)
    first = s[f == f.min()].std()                     # 第 0 折开头历史不足时的退化值（只影响第 0 折）
    return v / sd.fillna(first).values


def postprocess(fold_dir: Path, norm="fold", p=3.0, n_folds=24):
    files = sorted(fold_dir.glob("fold_*.parquet"))[:n_folds]
    R = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
    R = R[R.age == 0]
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    W = W.merge(R[R.model == A3[0]][["fold", "Timestamp", "y"]], on=["fold", "Timestamp"])
    W = W.sort_values("Timestamp").reset_index(drop=True)
    assert (W.Timestamp.diff().dropna() == pd.Timedelta("15min")).all()
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    f, y = W.fold.values, W.y.fillna(0).values
    cfg = json.load(open(ROOT / "results" / "postproc_selected.json"))
    norm_fn = (lambda v: P.causal_fold_norm(v, f)) if norm == "fold" else (lambda v: rolling_causal_norm(v, f, norm))
    for m in A3:
        W[m] = norm_fn(W[m].values)
    z = norm_fn(W[A3].mean(axis=1).values)
    sg = np.minimum(W[cfg["sigma"]].values, cfg["cap"] * W[f"{cfg['sigma']}_med30"].values)
    x = z * sg ** p
    lam = json.load(open(ROOT / "results" / "segment_selected.json"))["lam"]
    wk = (W.Timestamp.dt.dayofweek >= 5).values
    seg = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
    overall = fold_corr(z, y, f)[:24]
    final = x.copy()
    for k in np.unique(f):
        rows = f == k
        if k >= P.MIN_HIST:
            for lv in (False, True):
                r = np.nanmean(seg[lv][:k]) / np.mean(overall[:k])
                final[rows & (wk == lv)] *= float(np.clip(1 + lam * (r - 1), 0.5, 2.0))
    return W.Timestamp.values, f, y, final


def summarize(f, y, out):
    rho = pd.Series(fold_corr(out, y, f)[:24])
    sel, conf = rho[list(P.SEL)], rho[list(P.CONF)]
    sl = []
    for k in range(24):
        idx = np.where(f == k)[0]
        for h in range(2):
            j = idx[h * SLICE:(h + 1) * SLICE]
            sl.append(np.corrcoef(out[j], y[j])[0, 1])
    sl = np.array(sl)
    return dict(rho=rho, slices=sl,
                sel_mms=sel.mean() - sel.std(ddof=0), sel_mean=sel.mean(),
                conf_mms=conf.mean() - conf.std(ddof=0), conf_mean=conf.mean(),
                all_mean=rho.mean(), sl_mean=sl.mean(), sl_min=sl.min(), sl_q25=np.quantile(sl, 0.25),
                sl_pos=int((sl > 0).sum()))


def causality_check():
    """滚动标准化的因果性：把第 t0 根起的预测改成噪声，t0 之前的输出、以及 t0 处的分母都必须不变。"""
    rng = np.random.default_rng(42)
    v = rng.normal(size=6000)
    f = np.repeat(np.arange(3), 2000)
    t0 = 4000
    a = rolling_causal_norm(v, f, 672)
    v2 = v.copy()
    v2[t0:] = rng.normal(scale=50, size=len(v) - t0)
    b = rolling_causal_norm(v2, f, 672)
    assert np.array_equal(a[:t0], b[:t0]), "滚动标准化用到了未来预测"
    assert np.isclose(v[t0] / a[t0], v2[t0] / b[t0]), "t0 处的分母用到了 t0 及之后的预测"
    return True


def evaluate():
    variants = [("Baseline: A3 (locked)", BASE_DIR, "fold", 3.0),
                ("Exp 1a: 滚动标准化 W = 672（7 天）", BASE_DIR, 672, 3.0),
                ("Exp 1b: 滚动标准化 W = 960（10 天）", BASE_DIR, 960, 3.0),
                ("Exp 2a: p = 0.5", BASE_DIR, "fold", 0.5),
                ("Exp 2b: p = 0.7", BASE_DIR, "fold", 0.7),
                ("（参照）p = 1.0", BASE_DIR, "fold", 1.0),
                ("Exp 3: 多周期平滑训练目标", MH_DIR, "fold", 3.0)]
    causality_check()
    res, ts0 = {}, None
    for name, fold_dir, norm, p in variants:
        ts, f, y, out = postprocess(fold_dir, norm, p)
        if ts0 is None:
            ts0, y0 = ts, y
        assert (ts == ts0).all() and np.allclose(y, y0)
        res[name] = summarize(f, y, out)
    base = res["Baseline: A3 (locked)"]
    rows, adopt = [], []
    for name, r in res.items():
        d = r["slices"] - base["slices"]
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else 0.0
        ok = (r["sel_mms"] >= base["sel_mms"] and r["conf_mms"] >= base["conf_mms"]
              and r["sl_mean"] > base["sl_mean"] and r["sl_q25"] > base["sl_q25"] and t >= 2)
        is_base, is_ref = name.startswith("Baseline"), name.startswith("（参照）")
        if ok and not is_base and not is_ref:
            adopt.append(name)
        rows.append(f"| {name} | {r['sel_mean']:+.4f} | {r['sel_mms']:+.4f} | {r['conf_mean']:+.4f} | {r['conf_mms']:+.4f} | "
                    f"{r['sl_mean']:+.4f} | {r['sl_min']:+.4f} | {r['sl_q25']:+.4f} | {r['sl_pos']}/48 | "
                    f"{'—' if is_base else f'{t:+.2f}'} | {'—（基线）' if is_base else ('—（参照）' if is_ref else ('是' if ok else '否'))} |")
    chosen = max(adopt, key=lambda n: res[n]["sel_mms"]) if adopt else None
    L = ["# 短窗口稳健性实验（A3 基础上，只用训练期 24 × 30 天 CV）", "",
         "采用规则（事先约定）：选择集（第 6–17 折）mean−std ≥ A3，确认集（第 18–23 折）mean−std ≥ A3，"
         "48 个 15 天切片的均值与 25% 分位数都高于 A3，且逐切片配对差 t ≥ 2。", "",
         "| 变体 | 选择集均值 | 选择集 mean−std | 确认集均值 | 确认集 mean−std | 15 天切片均值 | 最差切片 | 25% 分位数 | 正切片 | 配对 t | 采用 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    L += ["", f"**结论：{'采用 ' + chosen if chosen else '没有变体通过采用规则，保留 A3 不变'}。**", "",
          "滚动标准化的因果性检查（改动第 t0 根起的预测，t0 之前的输出逐位不变、t0 处分母不变）：通过。", "",
          "## 逐折 Pearson（24 折）", "", pd.DataFrame({k: v["rho"] for k, v in res.items()}).round(4).to_markdown(), "",
          "## 15 天切片 Pearson（48 个）", "", pd.DataFrame({k: v["slices"] for k, v in res.items()}).round(4).to_markdown(), ""]
    (ROOT / "results" / "short_window_cv.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:len(rows) + 8]))
    return chosen


if __name__ == "__main__":
    np.random.seed(42)
    cmd = sys.argv[1]
    if cmd == "base":
        P.prepare_data()
        P.train_folds(*P.build_features())
    elif cmd == "mh":
        train_mh(include_test="--test" in sys.argv)
    elif cmd == "audit":
        P.prepare_data()
        a = P.leakage_audit(*P.build_features())
        t = a["tamper"]
        print("15 项篡改测试 mismatched_cols 全为 0：", bool((t.mismatched_cols == 0).all()), "，共", len(t), "项")
    else:
        evaluate()
