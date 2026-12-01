"""
Step 3 / 模型家族 (models.py)
=============================
四个异构模型共用同一接口：fit(X, y) / predict(X)。
- 目标已在外部做 y / causal_sigma 并按家族裁剪，这里只负责拟合。
- 每个模型内部用「inner holdout」做早停 / 选 alpha：训练样本按时间取最后 10% 作 holdout，
  与前段之间空出 purge+embargo = 97 行，避免滚动特征自相关泄露进早停判断。
- 全部种子由参数显式传入（LightGBM / CatBoost 无全局种子）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import config as C
from cv import pearson

SEEDS = [42, 1024, 2026]
HOLDOUT_FRAC = 0.10
INNER_GAP = C.PURGE + C.EMBARGO

BASE_EXCLUDE_PREFIX = "z_inter_"            # 基础特征 = 全部 z_ 特征去掉交互项
REGIME_FEATURES = [                          # 低维体制专家的核心特征
    "z_inter_mom_volratio", "z_inter_mom30_volratio", "z_inter_clpos_trend",
    "z_inter_body_vsurp", "z_inter_rev_regime",
    "z_vsurp_96", "z_dlogv_96", "z_amihud_96", "z_corr_cv_16", "z_clpos_ewm4", "z_volratio_rv_4_96",
]


def inner_split(n: int) -> tuple[np.ndarray, np.ndarray]:
    """按时间切 (inner_train, inner_holdout)，二者间隔 INNER_GAP 行。"""
    h = int(n * HOLDOUT_FRAC)
    return np.arange(0, n - h - INNER_GAP), np.arange(n - h, n)


# ---------------------------------------------------------------------------
class LGBMulti:
    """多种子 LightGBM（强正则浅树），inner holdout 早停，种子间预测取平均。"""
    PARAMS = dict(objective="regression", max_depth=4, num_leaves=15, learning_rate=0.02,
                  min_child_samples=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                  reg_alpha=5.0, reg_lambda=20.0, verbosity=-1, n_jobs=0,
                  deterministic=True, force_row_wise=True)

    def __init__(self, seeds=SEEDS, max_rounds=3000, patience=200):
        self.seeds, self.max_rounds, self.patience = list(seeds), max_rounds, patience
        self.boosters, self.best_iters = [], []

    def fit(self, X: np.ndarray, y: np.ndarray):
        import lightgbm as lgb
        tr, ho = inner_split(len(X))
        self.boosters, self.best_iters = [], []
        for s in self.seeds:
            p = dict(self.PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s, data_random_seed=s)
            dtr = lgb.Dataset(X[tr], y[tr], params=p, free_raw_data=False)   # data_random_seed 随种子，需分别构建
            dho = lgb.Dataset(X[ho], y[ho], reference=dtr, params=p)
            b = lgb.train(p, dtr, num_boost_round=self.max_rounds, valid_sets=[dho],
                          callbacks=[lgb.early_stopping(self.patience, verbose=False)])
            self.boosters.append(b)
            self.best_iters.append(int(b.best_iteration))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([b.predict(X, num_iteration=b.best_iteration) for b in self.boosters], axis=0)


class CatMulti:
    """多种子 CatBoost（对称浅树），inner holdout 早停（use_best_model），种子间取平均。"""
    PARAMS = dict(depth=4, learning_rate=0.025, l2_leaf_reg=10.0, rsm=0.6, loss_function="RMSE",
                  verbose=0, allow_writing_files=False, thread_count=-1)

    def __init__(self, seeds=SEEDS, max_rounds=2000, patience=200):
        self.seeds, self.max_rounds, self.patience = list(seeds), max_rounds, patience
        self.models, self.best_iters = [], []

    def fit(self, X: np.ndarray, y: np.ndarray):
        from catboost import CatBoostRegressor
        tr, ho = inner_split(len(X))
        self.models, self.best_iters = [], []
        for s in self.seeds:
            m = CatBoostRegressor(iterations=self.max_rounds, random_seed=s,
                                  early_stopping_rounds=self.patience, use_best_model=True, **self.PARAMS)
            m.fit(X[tr], y[tr], eval_set=(X[ho], y[ho]))
            self.models.append(m)
            self.best_iters.append(int(m.get_best_iteration()))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict(X) for m in self.models], axis=0)


class RidgeCV:
    """闭式 Ridge（带截距）；alpha 在 inner holdout 上按 Pearson ρ 选择，再用全部训练样本重拟合。"""

    def __init__(self, alphas):
        self.alphas = list(alphas)
        self.alpha_, self.coef_, self.intercept_, self.holdout_rho = None, None, 0.0, {}

    @staticmethod
    def _solve(X, y, alpha):
        mx, my = X.mean(0), y.mean()
        Xc = X - mx
        A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
        coef = np.linalg.solve(A, Xc.T @ (y - my))
        return coef, my - mx @ coef

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = np.asarray(X, float), np.asarray(y, float)
        tr, ho = inner_split(len(X))
        self.holdout_rho = {}
        for a in self.alphas:
            coef, b = self._solve(X[tr], y[tr], a)
            self.holdout_rho[a] = pearson(y[ho], X[ho] @ coef + b)
        self.alpha_ = max(self.holdout_rho, key=lambda a: (self.holdout_rho[a], a))   # 同分取更强正则
        self.coef_, self.intercept_ = self._solve(X, y, self.alpha_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float) @ self.coef_ + self.intercept_


# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    name: str
    feature_set: str                    # "base" | "all" | "regime"
    clip: float                         # 目标 y/σ 的裁剪半径
    factory: Callable[[], object]
    prior_weight: float = 0.25
    bounds: tuple[float, float] = (0.0, 1.0)


def make_specs(quick: bool = False) -> dict[str, ModelSpec]:
    lgb_kw = dict(max_rounds=60, patience=20) if quick else {}
    cat_kw = dict(max_rounds=60, patience=20) if quick else {}
    return {
        "lgb": ModelSpec("lgb", "base", 8.0, lambda: LGBMulti(**lgb_kw), 0.30, (0.20, 0.40)),
        "cat": ModelSpec("cat", "base", 8.0, lambda: CatMulti(**cat_kw), 0.30, (0.20, 0.45)),
        "ridge": ModelSpec("ridge", "all", 5.0, lambda: RidgeCV([1e2, 1e3, 1e4, 1e5]), 0.20, (0.10, 0.30)),
        "regime_ridge": ModelSpec("regime_ridge", "regime", 5.0, lambda: RidgeCV([1e3, 1e4, 1e5, 5e5]),
                                  0.20, (0.10, 0.30)),
    }


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    zs = [c for c in columns if c.startswith("z_")]
    missing = [c for c in REGIME_FEATURES if c not in zs]
    assert not missing, f"regime 特征缺失: {missing}"
    return {"all": zs, "base": [c for c in zs if not c.startswith(BASE_EXCLUDE_PREFIX)],
            "regime": list(REGIME_FEATURES)}
