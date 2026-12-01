"""
XGBoost + MLP 两个新模型家族 (xgb_mlp.py)
==========================================
与 train.py 里的 LGB/Cat 同一套协议：
  - 目标 clip(Target/causal_sigma)，inner holdout（末 10%，与前段隔 97 行），按 holdout Pearson ρ 选轮数；
  - 最佳轮数规则同 train._stop_point（≥ min_rounds，最优后 patience 轮无提升即止）；
  - fixed_rounds 不为 None 时用全部数据训练固定轮数（final 模型，不留 holdout）。
MLP 用 sklearn MLPRegressor 的 partial_fit 逐 epoch 训练（本环境无法安装 torch），
每个 epoch 在 holdout 上算 Pearson ρ，保存最优 epoch 的权重。多种子取平均。
"""
from __future__ import annotations

import copy

import numpy as np

import models as M
from cv import pearson

PATIENCE = 80


def stop_point(history, min_rounds: int, patience: int):
    best, best_it = -np.inf, None
    for it, v in enumerate(history, 1):
        if it < min_rounds:
            continue
        if v > best:
            best, best_it = v, it
        if it - best_it >= patience:
            return best_it, it
    return (best_it if best_it is not None else len(history)), None


class XGBPearson:
    PARAMS = dict(objective="reg:squarederror", tree_method="hist", max_depth=4, eta=0.02, subsample=0.8,
                  colsample_bytree=0.6, min_child_weight=2000, reg_alpha=5.0, reg_lambda=20.0,
                  nthread=4, disable_default_eval_metric=1, verbosity=0)

    def __init__(self, seeds=M.SEEDS, max_rounds=3000, patience=PATIENCE, min_rounds=60, fixed_rounds=None):
        self.seeds, self.max_rounds, self.patience, self.min_rounds = list(seeds), max_rounds, patience, min_rounds
        self.fixed_rounds = fixed_rounds
        self.boosters, self.best_iters = [], []

    def fit(self, X, y):
        import xgboost as xgb
        fixed = self.fixed_rounds is not None
        tr, ho = (np.arange(len(X)), None) if fixed else M.inner_split(len(X))
        dtr = xgb.DMatrix(X[tr], label=y[tr])
        dho = None if fixed else xgb.DMatrix(X[ho], label=y[ho])
        self.boosters, self.best_iters = [], []
        for s in self.seeds:
            p = dict(self.PARAMS, seed=s)
            if fixed:
                b = xgb.train(p, dtr, num_boost_round=self.fixed_rounds)
                self.best_iters.append(int(self.fixed_rounds))
            else:
                res = {}
                b = xgb.train(p, dtr, num_boost_round=self.max_rounds, evals=[(dho, "ho")], evals_result=res,
                              custom_metric=lambda pred, d: ("pearson", pearson(d.get_label(), pred)),
                              maximize=True, verbose_eval=False)
                best_it, _ = stop_point(res["ho"]["pearson"], self.min_rounds, self.patience)
                self.best_iters.append(int(best_it))
            self.boosters.append(b)
        return self

    def predict(self, X):
        import xgboost as xgb
        d = xgb.DMatrix(X)
        return np.mean([b.predict(d, iteration_range=(0, n)) for b, n in zip(self.boosters, self.best_iters)], axis=0)


class MLPPearson:
    """3 个种子的小型 MLP（128-64，L2=1e-2，Adam lr=5e-4，batch 2048）。best_iters = 每个种子的最佳 epoch 数。"""

    def __init__(self, seeds=M.SEEDS, max_epochs=40, patience=5, min_epochs=3, fixed_rounds=None):
        self.seeds, self.max_epochs, self.patience, self.min_epochs = list(seeds), max_epochs, patience, min_epochs
        self.fixed_rounds = fixed_rounds
        self.nets, self.best_iters = [], []

    def _new(self, seed):
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=1e-2,
                            batch_size=2048, learning_rate_init=5e-4, random_state=seed)

    def fit(self, X, y):
        fixed = self.fixed_rounds is not None
        tr, ho = (np.arange(len(X)), None) if fixed else M.inner_split(len(X))
        self.nets, self.best_iters = [], []
        for s in self.seeds:
            net = self._new(s)
            if fixed:
                for _ in range(self.fixed_rounds):
                    net.partial_fit(X[tr], y[tr])
                self.best_iters.append(int(self.fixed_rounds))
            else:
                hist, snap, best = [], None, -np.inf
                for ep in range(1, self.max_epochs + 1):
                    net.partial_fit(X[tr], y[tr])
                    hist.append(pearson(y[ho], net.predict(X[ho])))
                    if ep >= self.min_epochs and hist[-1] > best:
                        best, snap = hist[-1], (copy.deepcopy(net.coefs_), copy.deepcopy(net.intercepts_))
                    if stop_point(hist, self.min_epochs, self.patience)[1] is not None:
                        break
                net.coefs_, net.intercepts_ = snap if snap else (net.coefs_, net.intercepts_)
                self.best_iters.append(int(stop_point(hist, self.min_epochs, self.patience)[0]))
            self.nets.append(net)
        return self

    def predict(self, X):
        return np.mean([n.predict(X) for n in self.nets], axis=0)
