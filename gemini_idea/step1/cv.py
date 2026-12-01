"""
Purged & Embargoed 时序交叉验证 (cv.py)
=========================================
取训练期最后 N_SPLITS × VAL_SIZE = 5 × 8,640 行，切成 5 个连续不重叠的 90 天验证窗 F0..F4。
第 k 折（val 起点 s_k）：

    |────── train = [0, s_k − purge − embargo) ──────|  purge(1) + embargo(96)  |── val_k ──|

- purge  = 1：Target_t 使用 Close_{t+1}，训练集最后一行 i 需满足 i+1 < s_k。
- embargo = 96（24h）：再剔除 96 行，切断滚动特征（最长窗口之内的自相关）的泄露。
两者**相加**，故训练集与验证集之间共空出 97 行；验证窗之后的数据一律不使用（扩展窗口，只用过去）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

import config as C


@dataclass(frozen=True)
class PurgedEmbargoTimeSeriesSplit:
    n_splits: int = C.N_SPLITS
    val_size: int = C.VAL_SIZE
    purge: int = C.PURGE
    embargo: int = C.EMBARGO

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        first_val = n_samples - self.n_splits * self.val_size
        if first_val <= self.purge + self.embargo:
            raise ValueError("样本数不足以切出所需的验证窗")
        for k in range(self.n_splits):
            s = first_val + k * self.val_size
            tr = np.arange(0, s - self.purge - self.embargo)
            va = np.arange(s, s + self.val_size)
            # 防御性断言：改参数时依然保证无泄露
            assert va.min() - tr.max() - 1 == self.purge + self.embargo
            assert tr.max() + 1 < va.min(), "purge 不足：训练标签触及验证期"
            assert len(va) == self.val_size
            yield tr, va

    def get_folds(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return list(self.split(n_samples))

    def describe(self, timestamps: pd.Series | pd.Index) -> pd.DataFrame:
        ts = pd.Series(pd.Index(timestamps)).reset_index(drop=True)
        rows = []
        for k, (tr, va) in enumerate(self.split(len(ts))):
            rows.append(dict(fold=f"F{k}", n_train=len(tr), train_end=ts[tr[-1]],
                             dropped=int(va[0] - tr[-1] - 1), val_start=ts[va[0]],
                             val_end=ts[va[-1]], n_val=len(va)))
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def pearson(y, p) -> float:
    """Pearson ρ；忽略非有限值，常数预测返回 0.0 而不是 NaN。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) < 3 or y.std() == 0 or p.std() == 0:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def evaluate_oof(y, oof, folds, name: str = "model", ddof: int = 0) -> dict:
    """每折 ρ、Mean、Std、Mean−Std，以及把全部验证窗拼接后的 Pooled OOF ρ。

    oof 只需在验证窗位置有值；其余位置会被忽略。Std 默认总体标准差 (ddof=0)。
    """
    y, oof = np.asarray(y, float), np.asarray(oof, float)
    fold_rho = np.array([pearson(y[va], oof[va]) for _, va in folds])
    va_all = np.concatenate([va for _, va in folds])
    assert np.isfinite(oof[va_all]).all(), "oof 在验证窗内含 NaN/inf"
    mean, std = float(fold_rho.mean()), float(fold_rho.std(ddof=ddof))
    return dict(name=name, fold_rho=fold_rho.tolist(), mean=mean, std=std,
                mean_minus_std=mean - std, pooled_rho=pearson(y[va_all], oof[va_all]))


def format_results(results: list[dict] | dict) -> str:
    """把 evaluate_oof 的结果渲染成 Markdown 表。"""
    results = [results] if isinstance(results, dict) else results
    k = len(results[0]["fold_rho"])
    head = "| Model | " + " | ".join(f"F{i}" for i in range(k)) + " | Mean | Std | Mean−Std | Pooled OOF ρ |"
    lines = [head, "|" + "---|" * (k + 5)]
    for r in results:
        cells = " | ".join(f"{v:+.4f}" for v in r["fold_rho"])
        lines.append(f"| {r['name']} | {cells} | {r['mean']:+.4f} | {r['std']:.4f} | "
                     f"{r['mean_minus_std']:+.4f} | {r['pooled_rho']:+.4f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    from data import load_train
    tr = load_train()
    n = len(tr)
    cv = PurgedEmbargoTimeSeriesSplit()
    print(cv.describe(tr[C.TS_COL]).to_string(index=False))
    folds = cv.get_folds(n)
    # 冒烟测试：折互不重叠、紧邻、覆盖最后 5×8640 行；oracle ρ=1，随机噪声 ρ≈0
    allv = np.concatenate([v for _, v in folds])
    assert len(allv) == 5 * 8640 and allv.max() == n - 1 and (np.diff(allv) == 1).all()
    y = tr[C.TARGET_COL].to_numpy()
    rng = np.random.default_rng(C.SEED)
    oof_noise = np.full(n, np.nan)
    oof_oracle = np.full(n, np.nan)
    for _, va in folds:
        oof_noise[va] = rng.normal(size=len(va))
        oof_oracle[va] = y[va]
    print(format_results([evaluate_oof(y, oof_oracle, folds, "oracle"),
                          evaluate_oof(y, oof_noise, folds, "random noise")]))
