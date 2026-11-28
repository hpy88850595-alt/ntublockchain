"""
Module 1：带清洗与隔离期的时序交叉验证 (Purged & Embargoed Time-Series CV)
==========================================================================

为什么不能用随机 KFold
---------------------
金融时序样本高度自相关，而且相邻样本的特征窗口大量重叠（例如 7 天波动率
在相邻两行之间只差一根 K 线）。随机打乱会让验证集样本的"孪生兄弟"出现在
训练集里，OOF 分数会被严重高估，到了私榜就会崩。

切分方式（扩展窗口，Expanding Window）
--------------------------------------
把训练期最后 ``n_splits × val_size`` 行切成 ``n_splits`` 个连续、不重叠的
验证块。第 k 折:

    |──────── train ────────|── embargo(96) ──|──── val_k ────|  (之后的数据不用)
    start                 s_k-96             s_k          s_k+val_size

- **Purge（清洗）**：训练样本 i 的标签使用 Close[i+1..i+h]（h = label_horizon = 1）。
  若 i + h ≥ s_k，它的标签就"看到"了验证期的价格，必须删除。
- **Embargo（隔离期）**：再额外删掉验证期前 96 根（24 小时），切断特征窗口
  重叠带来的短程自相关泄露。embargo ≥ h，所以 purge 实际上被 embargo 覆盖，
  但两者都显式实现并断言，以便改参数时依然正确。
- 只用验证块之前的数据训练，验证块之后的数据一律不用（不存在"用未来训练"）。

``mode="sliding"`` 时训练集只保留最近 ``train_size`` 行（滑动窗口）。

评估
----
``evaluate_oof`` 计算每一折的 Pearson ρ、5 折均值 / 标准差 / 均值−标准差
（稳健性指标，惩罚方差大的方案），以及把 5 折 OOF 拼接后的整体 ρ。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from gemini_idea.config import BARS_PER_DAY, EMBARGO_BARS


@dataclass
class PurgedEmbargoTimeSeriesSplit:
    n_splits: int = 5
    val_size: int = 90 * BARS_PER_DAY      # 每折验证 90 天（≈ 测试期 30 天的 3 倍，降低单折噪声）
    embargo: int = EMBARGO_BARS            # 24 小时隔离期
    label_horizon: int = 1                 # Target 用到 t+1 的收盘价
    mode: str = "expanding"                # "expanding" | "sliding"
    train_size: int | None = None          # sliding 模式下的训练窗口长度
    min_train_size: int = 30 * BARS_PER_DAY

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """对已按时间升序排列的 n_samples 行生成 (train_idx, val_idx)。"""
        assert self.mode in ("expanding", "sliding")
        assert self.embargo >= 0 and self.label_horizon >= 1
        first_val = n_samples - self.n_splits * self.val_size
        if first_val <= 0:
            raise ValueError("样本数不足以切出所需的验证块")
        for k in range(self.n_splits):
            s = first_val + k * self.val_size
            e = s + self.val_size
            # purge：标签窗口 [i+1, i+h] 不能触及验证期 → i ≤ s - h - 1
            purge_end = s - self.label_horizon
            # embargo：再空出 embargo 根
            train_end = min(purge_end, s - self.embargo)
            train_start = 0
            if self.mode == "sliding":
                assert self.train_size, "sliding 模式需要 train_size"
                train_start = max(0, train_end - self.train_size)
            if train_end - train_start < self.min_train_size:
                raise ValueError(f"第 {k} 折训练样本过少")
            tr = np.arange(train_start, train_end)
            va = np.arange(s, e)
            self._check(tr, va)
            yield tr, va

    def _check(self, tr: np.ndarray, va: np.ndarray) -> None:
        # 训练集完全位于验证集之前，且两者间至少隔 embargo 根
        assert tr.max() < va.min()
        assert va.min() - tr.max() - 1 >= self.embargo, "embargo 不足"
        assert tr.max() + self.label_horizon < va.min(), "purge 不足：训练标签触及验证期"

    def describe(self, timestamps: pd.Series) -> pd.DataFrame:
        """打印每折的时间范围，便于写入报告。"""
        ts = pd.Series(timestamps).reset_index(drop=True)
        rows = []
        for k, (tr, va) in enumerate(self.split(len(ts))):
            rows.append(dict(
                fold=k, train_start=ts[tr[0]], train_end=ts[tr[-1]], n_train=len(tr),
                gap_bars=int(va[0] - tr[-1] - 1),
                val_start=ts[va[0]], val_end=ts[va[-1]], n_val=len(va),
            ))
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 评估函数
# ---------------------------------------------------------------------------
def pearson(y: np.ndarray, p: np.ndarray) -> float:
    """竞赛指标：Pearson ρ。忽略 NaN；预测为常数时返回 0（而不是 NaN）。"""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) < 3 or p.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def evaluate_oof(y: np.ndarray, oof: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
                 name: str = "model", fold_offset: int = 0) -> dict:
    """每折 ρ + 汇总统计。oof 只在验证块位置有值（其余为 NaN）。"""
    per_fold = [pearson(y[va], oof[va]) for _, va in folds]
    va_all = np.concatenate([va for _, va in folds])
    arr = np.array(per_fold)
    return dict(
        name=name,
        fold_rho=per_fold,
        mean=float(arr.mean()),
        std=float(arr.std(ddof=0)),
        mean_minus_std=float(arr.mean() - arr.std(ddof=0)),
        oof_rho=pearson(y[va_all], oof[va_all]),   # 5 折 OOF 拼接后的整体 ρ
        n_pos=int((arr > 0).sum()),
        fold_offset=fold_offset,
    )


def results_to_markdown(results: list[dict]) -> str:
    """把多个 evaluate_oof 结果整理成 Markdown 表格。"""
    if not results:
        return ""
    k = len(results[0]["fold_rho"])
    off = results[0].get("fold_offset", 0)
    head = "| 模型 | " + " | ".join(f"F{i + off}" for i in range(k)) + " | 均值 | 标准差 | 均值−标准差 | OOF ρ | 正折数 |"
    sep = "|" + "---|" * (k + 6)
    lines = [head, sep]
    for r in results:
        cells = " | ".join(f"{v:+.4f}" for v in r["fold_rho"])
        lines.append(f"| {r['name']} | {cells} | {r['mean']:+.4f} | {r['std']:.4f} | "
                     f"{r['mean_minus_std']:+.4f} | {r['oof_rho']:+.4f} | {r['n_pos']}/{k} |")
    return "\n".join(lines)


def cross_validate(fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   n_samples: int, splitter: PurgedEmbargoTimeSeriesSplit
                   ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """通用折循环：fit_predict(train_idx, val_idx) → 验证块预测。返回 (oof, folds)。

    Module 3 的每个模型只需实现 fit_predict，所有折内预处理（Winsorize 阈值、
    缩放器等）都必须只在 train_idx 上拟合。
    """
    folds = list(splitter.split(n_samples))
    oof = np.full(n_samples, np.nan)
    for tr, va in folds:
        oof[va] = fit_predict(tr, va)
    return oof, folds
