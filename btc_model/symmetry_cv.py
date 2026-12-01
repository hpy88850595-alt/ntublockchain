"""
方向对称增强 × σ 幂次 —— segment_A 24 × 30 天验证上的 CV 实验（只用训练期标签）
==================================================================================

    python -m btc_model.symmetry_cv check      # 镜像因子的正确性检查
    python -m btc_model.symmetry_cv base       # 基线：segment_A 原样训练（= final_pipeline.train_folds）
    python -m btc_model.symmetry_cv sym        # 对称：原始 + 镜像数据一起训练
    python -m btc_model.symmetry_cv eval       # 4 个变体的比较 → results/symmetry_cv.md

镜像市场：价格取倒数（log 价格取负），High 与 Low 互换，成交量不变；用与原始数据完全相同的
因果函数重新计算全部 156 个因子（HMM 参数沿用原始数据上的拟合）。例外：amihud_96、dollarvol_z96
依赖价格水平（价格 × 成交量），镜像中保持原值（流动性与方向无关）。镜像后收益、动量等方向性因子
变号，波动率、成交量等不变，影线等成对因子互换——不需要手工标注哪些因子带方向。

对称模型：在 (x, y) ∪ (x_mirror, −y) 上训练（样本权重相同），预测
    p = 0.5 × (f(x) − f(x_mirror))
保证"行情镜像 → 预测反号"，去掉只依赖市场状态、与方向无关的偏差。超参数不变。

事先约定的采用规则：变体必须在第 6–17 折 mean−std **和** 第 18–23 折 mean 上都优于基线才采用。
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
from btc_model.es_vn import es_vn_features, sigma   # noqa: E402
from btc_model.features import base_features, fit_hmm, hmm_filter, load_ohlcv, mtf_features  # noqa: E402

BASE_DIR = ROOT / "outputs" / "segment_A"           # 与 final_pipeline 共用
SYM_DIR = ROOT / "outputs" / "segment_A_sym"
MIRROR_CACHE = ROOT / "outputs" / "features_esvn_mirror.parquet"
A3 = P.A3
LEVEL_DEPENDENT = ["amihud_96", "dollarvol_z96"]


def mirror_ohlcv(df):
    m = df.copy()
    m["Open"], m["Close"] = 1.0 / df["Open"], 1.0 / df["Close"]
    m["High"], m["Low"] = 1.0 / df["Low"], 1.0 / df["High"]
    return m


def load_mirror():
    """镜像市场上的 156 个因子，与 FC.load() 行对齐（2018 起）。"""
    if MIRROR_CACHE.exists():
        return pd.read_parquet(MIRROR_CACHE)
    df = load_ohlcv("data/train.csv", "test.csv")
    df = df[df.Timestamp >= "2017-01-01"].reset_index(drop=True)
    params = fit_hmm(df, fit_end=FC.HMM_FIT_END)       # 与原始管线相同的 HMM 参数
    m = mirror_ohlcv(df)
    b = base_features(m)
    out = pd.concat([df[["Timestamp"]], b, mtf_features(m), hmm_filter(m, params), es_vn_features(m, b)], axis=1)
    out["sigma"] = sigma(m).values
    # 依赖价格水平的流动性因子（价格 × 成交量）在价格取倒数后含义改变；流动性与方向无关，镜像中保持原值
    orig = base_features(df)
    for c in LEVEL_DEPENDENT:
        out[c] = orig[c].values
    out = out[out.Timestamp >= FC.TRAIN_START].reset_index(drop=True)
    out.to_parquet(MIRROR_CACHE)
    return out


def check():
    P.prepare_data()
    d, sets = P.build_features()
    m = load_mirror()
    assert (d.Timestamp.values == m.Timestamp.values).all()
    cols = sets["all"]
    a, b = d[cols].astype("float64"), m[cols].astype("float64")
    ok = a.notna() & b.notna()
    odd = ((a + b).abs() <= 1e-4 * (a.abs() + 1e-6)).where(ok).mean()
    even = ((a - b).abs() <= 1e-4 * (a.abs() + 1e-6)).where(ok).mean()
    kind = pd.Series(np.where(odd > 0.99, "变号", np.where(even > 0.99, "不变", "其他")), index=cols)
    print(kind.value_counts().to_string())
    print("σ 不变：", bool(np.allclose(d.sigma, m.sigma)))
    for c in ["ret_lag0", "vol_96", "body", "vn_ret_4", "hl_range"]:
        if c in cols:
            print(f"  {c:10s} → {kind[c]}")
    print("其他（影线互换、RSI/收盘位置等非线性映射、HMM 等）示例：", list(kind[kind == "其他"].index[:12]))


def train_sym():
    d, sets = P.build_features()
    m = load_mirror()
    assert (d.Timestamp.values == m.Timestamp.values).all()
    SYM_DIR.mkdir(parents=True, exist_ok=True)
    ts, y, sg = d.Timestamp, d.Target.values, d.sigma.values
    lab = (d.Target.notna() & ~d.is_test).values
    t0 = time.time()
    for k in range(FC.N_FOLDS):                        # 只做 24 个验证折；采用后再训练测试折
        path = SYM_DIR / f"fold_{k:02d}.parquet"
        if path.exists():
            continue
        vs = FC.fold_start(k)
        tr = lab & (ts < vs - FC.EMBARGO).values
        va = ((ts >= vs) & (ts < vs + pd.Timedelta(days=FC.FOLD_DAYS))).values
        w = FC.time_weights(ts[tr], vs)
        rows = []
        for name in A3:
            algo, fs, vn, hp = FC.MODELS[name]
            hp = dict(hp, seeds=P.SEEDS)
            cols = sets[fs]
            X, Xm = d[cols].values, m[cols].values
            ytr = np.clip(y[tr] / sg[tr], -10, 10) if vn else y[tr]
            Xtr = np.concatenate([X[tr], Xm[tr]])
            Ytr = np.concatenate([ytr, -ytr])
            Wtr = np.concatenate([w, w])
            p, pm = FC.fit_predict(algo, Xtr, Ytr, Wtr, [X[va], Xm[va]], hp)
            pred = 0.5 * (p - pm)
            pz = pred if vn else pred / sg[va]
            rows.append(pd.DataFrame({"model": name, "fold": k, "age": 0, "Timestamp": ts[va].values,
                                      "pred_z": pz, "sigma": sg[va], "y": y[va]}))
        pd.concat(rows, ignore_index=True).to_parquet(path)
        print(f"  fold {k} 完成，累计 {time.time() - t0:.0f}s", flush=True)


def evaluate():
    variants = [("基线（当前提交，σ³）", BASE_DIR, 3.0), ("σ¹", BASE_DIR, 1.0),
                ("方向对称，σ³", SYM_DIR, 3.0), ("方向对称 + σ¹", SYM_DIR, 1.0)]
    rows, per_fold = [], {}
    for name, fold_dir, p in variants:
        P.FOLD_DIR = fold_dir
        P.CFG = dict(json.load(open(ROOT / "results" / "postproc_selected.json")), p=p)
        res = P.postprocess()
        s = res["rho"]["最终（+周末权重）"]
        sel, conf = s[list(P.SEL)], s[list(P.CONF)]
        rows.append(dict(name=name, sel_mean=sel.mean(), sel_std=sel.std(ddof=0), sel_mms=sel.mean() - sel.std(ddof=0),
                         conf_mean=conf.mean(), all_mean=s.mean(), n_pos=int((s > 0).sum())))
        per_fold[name] = s
    base = rows[0]
    L = ["# 方向对称增强 × σ 幂次（segment_A，24 × 30 天验证，只用训练期标签）", "",
         "采用规则（事先约定）：第 6–17 折 mean−std **和** 第 18–23 折 mean 都优于基线。", "",
         "| 变体 | 第 6–17 折均值 | 标准差 | 均值−标准差 | 第 18–23 折均值 | 全 24 折均值 | 正折 | 是否满足采用规则 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        adopt = "—（基线）" if r is base else ("是" if (r["sel_mms"] > base["sel_mms"] and r["conf_mean"] > base["conf_mean"]) else "否")
        L.append(f"| {r['name']} | {r['sel_mean']:+.4f} | {r['sel_std']:.4f} | {r['sel_mms']:+.4f} | {r['conf_mean']:+.4f} | "
                 f"{r['all_mean']:+.4f} | {r['n_pos']}/24 | {adopt} |")
    L += ["", "## 逐折 Pearson", "", pd.DataFrame(per_fold).round(4).to_markdown(), ""]
    (ROOT / "results" / "symmetry_cv.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:4 + len(rows) + 2]))


if __name__ == "__main__":
    np.random.seed(42)
    {"check": check, "base": lambda: (P.prepare_data(), P.train_folds(*P.build_features())),
     "sym": train_sym, "eval": evaluate}[sys.argv[1]]()
