"""
Step 3 / 训练 (train.py)
========================
对每个模型：5 个 purged+embargoed 折各训练一次得到 OOF（验证窗预测），再训练一个 final 模型预测 test。
树模型用「最大化 inner holdout Pearson ρ」早停（至少 60 轮、耐心 80 轮）；final 模型不再留 holdout，
直接把轮数固定为 5 折最佳轮数的中位数（Ridge：5 折最优 alpha 的几何中位数）。
另存 test_bagged = 5 个折内模型对 test 预测的等权平均（尺度与 OOF 天然一致）。
- 只用 2017-01-01 之后的行训练；目标 = clip(Target / causal_sigma, ±clip)。
- 特征来自 Step 2 的 build_features（只用 ≤ t 行信息）；test 只提供 OHLCV 来计算因果特征，
  本脚本不读取 test 的 Close 做任何收益计算或评分。
- 每个模型结果写入 outputs/pred_<name>.npz（已存在则跳过，--force 重跑），可断点续训。

用法：python train.py [--models lgb,cat,ridge,regime_ridge] [--quick] [--force]
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

import config as C
import features as FE
import models as M
from cv import PurgedEmbargoTimeSeriesSplit, evaluate_oof, format_results, pearson
from data import concat_train_test, load_test, load_train
from mlp_np import MLPNP
from xgb_mlp import MLPPearson, XGBPearson

TRAIN_START = pd.Timestamp("2017-01-01")
MIN_ROUNDS, PATIENCE = 60, 80


# ---------------------------------------------------------------------------
# Pearson 早停的树模型。放在 train.py 里（模块名 train），pickle 时引用 train.<类名>。
# ---------------------------------------------------------------------------
def _stop_point(history, min_rounds: int, patience: int):
    """给定逐轮验证 ρ，返回 (best_iter, stopped_at)：只在 ≥ min_rounds 的轮次里选最优，
    最优之后 patience 轮没有提升就停（轮次从 1 计）。stopped_at=None 表示跑满。"""
    best, best_it = -np.inf, None
    for it, v in enumerate(history, 1):
        if it < min_rounds:
            continue
        if v > best:
            best, best_it = v, it
        if it - best_it >= patience:
            return best_it, it
    return (best_it if best_it is not None else len(history)), None


class LGBPearson:
    """多种子 LightGBM；fixed_rounds=None 时用 inner holdout + Pearson 早停，否则用全部数据训练固定轮数。"""
    PARAMS = dict(M.LGBMulti.PARAMS, metric="None")

    def __init__(self, seeds=M.SEEDS, max_rounds=3000, patience=PATIENCE, min_rounds=MIN_ROUNDS, fixed_rounds=None):
        self.seeds, self.max_rounds, self.patience, self.min_rounds = list(seeds), max_rounds, patience, min_rounds
        self.fixed_rounds = fixed_rounds
        self.boosters, self.best_iters = [], []

    def fit(self, X, y):
        import lightgbm as lgb
        fixed = self.fixed_rounds is not None
        tr, ho = (np.arange(len(X)), None) if fixed else M.inner_split(len(X))
        self.boosters, self.best_iters = [], []
        for s in self.seeds:
            p = dict(self.PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s, data_random_seed=s)
            dtr = lgb.Dataset(X[tr], y[tr], params=p, free_raw_data=False)
            if fixed:
                b = lgb.train(p, dtr, num_boost_round=self.fixed_rounds)
                self.best_iters.append(int(self.fixed_rounds))
            else:
                dho = lgb.Dataset(X[ho], y[ho], reference=dtr, params=p)
                hist = []

                def feval(preds, data):
                    return "pearson", pearson(data.get_label(), preds), True

                def stopper(env, hist=hist):                 # 记录每轮 ρ；到点抛 EarlyStopException
                    hist.append(env.evaluation_result_list[0][2])
                    best_it, stop = _stop_point(hist, self.min_rounds, self.patience)
                    if stop is not None:
                        raise lgb.callback.EarlyStopException(best_it - 1, env.evaluation_result_list)
                stopper.order = 30

                b = lgb.train(p, dtr, num_boost_round=self.max_rounds, valid_sets=[dho], feval=feval,
                              callbacks=[stopper])
                self.best_iters.append(int(_stop_point(hist, self.min_rounds, self.patience)[0]))
            self.boosters.append(b)
        return self

    def predict(self, X):
        return np.mean([b.predict(X, num_iteration=n) for b, n in zip(self.boosters, self.best_iters)], axis=0)


class _PearsonMetric:
    """CatBoost 自定义评估指标：验证集 Pearson ρ（越大越好）。"""
    def is_max_optimal(self):
        return True

    def evaluate(self, approxes, target, weight):
        return pearson(np.asarray(target), np.asarray(approxes[0])), 1.0

    def get_final_error(self, error, weight):
        return error


class CatPearson:
    """多种子 CatBoost：跑满 max_rounds 并逐轮记录验证 ρ，按同一规则（≥60 轮、耐心 80）确定最佳轮数后 shrink。"""
    PARAMS = dict(M.CatMulti.PARAMS)

    def __init__(self, seeds=M.SEEDS, max_rounds=2000, patience=PATIENCE, min_rounds=MIN_ROUNDS, fixed_rounds=None):
        self.seeds, self.max_rounds, self.patience, self.min_rounds = list(seeds), max_rounds, patience, min_rounds
        self.fixed_rounds = fixed_rounds
        self.models, self.best_iters = [], []

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        fixed = self.fixed_rounds is not None
        tr, ho = (np.arange(len(X)), None) if fixed else M.inner_split(len(X))
        self.models, self.best_iters = [], []
        for s in self.seeds:
            if fixed:
                m = CatBoostRegressor(iterations=self.fixed_rounds, random_seed=s, **self.PARAMS)
                m.fit(X[tr], y[tr])
                self.best_iters.append(int(self.fixed_rounds))
            else:
                m = CatBoostRegressor(iterations=self.max_rounds, random_seed=s, eval_metric=_PearsonMetric(),
                                      use_best_model=False, **self.PARAMS)
                m.fit(X[tr], y[tr], eval_set=(X[ho], y[ho]))
                hist = next(iter(m.get_evals_result()["validation"].values()))
                best_it, _ = _stop_point(hist, self.min_rounds, self.patience)
                m.shrink(best_it)
                self.best_iters.append(int(best_it))
            self.models.append(m)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def build(name: str, quick: bool = False, fixed=None):
    """name → 模型实例。fixed：树模型的固定轮数 / Ridge 的固定 alpha（final 模型用）。"""
    kw = dict(max_rounds=150, min_rounds=20, patience=20) if quick else {}
    if name == "lgb":
        return LGBPearson(fixed_rounds=fixed, **kw)
    if name == "cat":
        return CatPearson(fixed_rounds=fixed, **kw)
    if name == "xgb":
        return XGBPearson(fixed_rounds=fixed, **kw)
    if name == "mlp2":        # 调参选中：128-64、无 dropout、Pearson 相关性损失
        return MLPNP(hidden=(128, 64), dropout=0.0, loss="corr", fixed_rounds=fixed,
                     **(dict(max_epochs=6, min_epochs=2, patience=2) if quick else {}))
    if name == "mlp2base":    # numpy 实现的基线：128-64、无 dropout、MSE
        return MLPNP(hidden=(128, 64), dropout=0.0, loss="mse", fixed_rounds=fixed,
                     **(dict(max_epochs=6, min_epochs=2, patience=2) if quick else {}))
    if name == "mlp":
        return MLPPearson(fixed_rounds=fixed, **(dict(max_epochs=6, min_epochs=2, patience=2) if quick else {}))
    return M.RidgeCV([fixed] if fixed is not None else M.make_specs()[name].factory().alphas)


def fold_config(m):
    return getattr(m, "best_iters", None) or m.alpha_


def final_setting(name: str, per_fold: list):
    """5 折配置 → final 模型的固定设置：树取全部（折×种子）最佳轮数的中位数，Ridge 取 alpha 的几何中位数。"""
    if name in ("lgb", "cat", "xgb", "mlp", "mlp2", "mlp2base"):
        return int(np.median(np.concatenate([np.atleast_1d(v) for v in per_fold])))
    return float(f"{np.exp(np.median(np.log(per_fold))):.6g}")   # 去掉 exp/log 的浮点噪声
OUT_DIR = C.PKG_DIR / "outputs"


def load_matrix():
    train, test = load_train(), load_test()
    full, i0 = concat_train_test(train, test)
    feats = FE.build_features(full)
    return train, test, full, i0, feats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb,cat,ridge,regime_ridge")
    ap.add_argument("--quick", action="store_true", help="冒烟测试：树模型只跑很少轮数，结果写到 outputs_quick/")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out_dir = C.PKG_DIR / ("outputs_quick" if args.quick else "outputs")
    out_dir.mkdir(exist_ok=True)

    train, test, full, i0, feats = load_matrix()
    fsets = M.feature_sets(list(feats.columns))
    print({k: len(v) for k, v in fsets.items()}, "（特征集大小）")
    sigma = feats["causal_sigma"].to_numpy()
    y_raw = train[C.TARGET_COL].to_numpy()
    use = (full.index[:i0] >= TRAIN_START)                     # 2017 之后的高流动性行
    folds = PurgedEmbargoTimeSeriesSplit().get_folds(i0)
    print(f"训练行数（2017+）：{int(use.sum()):,} / {i0:,}；折数 {len(folds)}")

    specs = dict(M.make_specs(args.quick))
    specs["xgb"] = M.ModelSpec("xgb", "base", 8.0, None)          # 55 基础特征，clip ±8（同 lgb/cat）
    specs["mlp"] = M.ModelSpec("mlp", "all", 5.0, None)
    specs["mlp2"] = M.ModelSpec("mlp2", "all", 5.0, None)
    specs["mlp2base"] = M.ModelSpec("mlp2base", "all", 5.0, None)           # 60 个特征，clip ±5（同 ridge）
    for name in args.models.split(","):
        path = out_dir / f"pred_{name}.npz"
        if path.exists() and not args.force:
            print(f"[{name}] 已存在，跳过（--force 重跑）")
            continue
        spec = specs[name]
        cols = fsets[spec.feature_set]
        X = feats[cols].to_numpy(float)
        Xte = X[i0:]
        y = np.clip(y_raw / sigma[:i0], -spec.clip, spec.clip)
        oof = np.full(i0, np.nan)
        fold_models, fold_test, per_fold = [], [], []
        t0 = time.time()
        for k, (tr, va) in enumerate(folds):
            tr = tr[use[tr]]
            m = build(name, args.quick).fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
            fold_models.append(m)
            fold_test.append(m.predict(Xte))
            per_fold.append(fold_config(m))
            print(f"[{name}] F{k} 完成  train={len(tr):,}  配置={per_fold[-1]}  {time.time() - t0:.0f}s", flush=True)
        # final：不留 holdout，轮数 / alpha 取 5 折中位数，用全部 2017+ 训练行
        fixed = final_setting(name, per_fold)
        tr_all = np.flatnonzero(use)
        final = build(name, args.quick, fixed).fit(X[tr_all], y[tr_all])
        test_final = final.predict(Xte)
        test_bagged = np.mean(fold_test, axis=0)               # 5 个折内模型的等权平均
        res = evaluate_oof(y_raw, oof, folds, name)            # 原始预测直接对 raw Target 的 ρ
        print(format_results(res))
        print(f"[{name}] final 固定设置={fixed}  test σ: final={test_final.std():.4f} bagged={test_bagged.std():.4f} "
              f"OOF σ={np.concatenate([oof[va] for _, va in folds]).std():.4f}  总耗时 {time.time() - t0:.0f}s\n", flush=True)
        np.savez(path, oof=oof, test=test_final, test_bagged=test_bagged, test_folds=np.array(fold_test),
                 cols=np.array(cols), fold_config=np.array(str(per_fold)), final_setting=np.array(str(fixed)))
        with open(out_dir / f"final_{name}.pkl", "wb") as f:
            pickle.dump(dict(spec_name=name, features=cols, clip=spec.clip, model=final,
                             fold_models=fold_models, fold_config=per_fold, final_setting=fixed), f)


if __name__ == "__main__":
    import train as _self          # 以模块名 train 运行，使 pickle 里的类引用为 train.<类名>
    _self.main()
