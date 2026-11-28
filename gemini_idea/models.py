"""
Module 3：异构模型定义 (Heterogeneous models)
=============================================

所有模型都实现同一接口::

    m = Model(feature_cols, seed=42)
    m.fit(train_frame, holdout_frame)   # holdout 只用于选轮数 / α / epoch
    m.refit(full_train_frame)           # （可选）用选好的超参在全部训练数据上重训
    p = m.predict(frame)                # 输出 z 空间预测（预测 Target/σ）

训练目标：波动率归一化收益 ``y_n = Target / σ_t``（σ_t = aux_sigma_ewm1d，因果）。
BTC 的收益方差随时间变化剧烈，直接拟合原始 Target 时，少数高波动时段会主导
损失；除以 σ 之后各时段权重更均衡。预测 × σ 即回到收益空间（Module 4 再决定
σ 的幂次）。

超参选择原则（避免"拍脑袋"，也避免偷看验证集）：每一折都只在**训练折内部**
留出最后 90 天作为 inner holdout（中间同样隔 96 根），在 inner holdout 上按
Pearson 选轮数 / α / epoch，再用全部训练折重训。验证块从不参与任何选择。

特征路由与标签截断（当前最优底座，见 results/gemini/ablation.md）：

    模型            特征                          标签 clip(Target/σ)
    lgb / cat / nn  第一版 72 个（base_cols）      ±8
    xgb             第一版 72 个                   ±8
    ridge           72 + 5 个体制交互 = 77         ±5
    regime_ridge    REGIME_COLS 12 个              ±5

（Row C 消融中 lgb / cat / xgb 可额外使用 features.NEW_COLS 的 12 个新因子。）

A. LightGBM / CatBoost：第一版超参（Huber，max_depth 4，大叶子样本数，列采样 0.6）。
   XGBoost：深度优先强正则，Pseudo-Huber 损失（reg:pseudohubererror，slope = 1σ）。
   三者都支持 seed 参数，用于多种子平均。
B. Ridge：折内 1% / 99% 分位 Winsorize + 折内 StandardScaler（只在训练折上拟合），
   高偏差低方差，捕捉线性结构。
   ``regime_ridge``：低维交互专家，只用 12 个体制交互 / 低共线性因子
   （``REGIME_COLS``），强 L2 正则，让线性模型把交互因子的信号直接传到融合层。
C. 1D-CNN + GRU（第一版，含最后一步的线性跳连）：输入过去 16 根 K 线的特征序列，
   以全局 batch 上的**负 Pearson 相关**为损失。只使用第一版的 72 个特征，
   seed = 42 时与第一版逐位一致。
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from gemini_idea.config import CAT_SEED_PARAMS, LGB_SEED_PARAMS, SEED, XGB_SEED_PARAMS, set_global_seed
from gemini_idea.cv import pearson
from gemini_idea.features import NEW_COLS

N_THREADS = 4
SIGMA_COL = "aux_sigma_ewm1d"
Y_CLIP = 5.0          # Ridge / regime_ridge：训练标签 clip(Target/σ, −5, 5)
GBDT_Y_CLIP = 8.0     # lgb / cat / xgb / nn：第一版的 ±8
NN_Y_CLIP = GBDT_Y_CLIP

# 低维交互专家使用的 12 个特征
REGIME_COLS = [
    "z_inter_mom_volratio", "z_inter_mom30_volratio", "z_inter_clpos_trend", "z_inter_body_vsurp",
    "z_inter_rev_regime", "z_vsurp_96", "z_dlogv_96", "z_amihud_96", "z_corr_cv_16",
    "z_clpos_ewm4", "z_volratio_rv_4_96", "cal_dow_cos",
]


def base_cols(cols: list[str]) -> list[str]:
    """第一版的 72 个特征（去掉体制交互与新因子），保持原有相对顺序。"""
    return [c for c in cols if not c.startswith("z_inter_") and c not in NEW_COLS]


def ridge_cols(cols: list[str]) -> list[str]:
    """Ridge：72 个基础特征 + 5 个体制交互 = 77。"""
    return [c for c in cols if c not in NEW_COLS]


def base_plus_new_cols(cols: list[str]) -> list[str]:
    """Row C：72 个基础特征 + 12 个新因子（VWAP / CMF / YZ / 多尺度 z-score）。"""
    return base_cols(cols) + [c for c in cols if c in NEW_COLS]


def norm_target(frame: pd.DataFrame, clip: float = Y_CLIP) -> np.ndarray:
    """波动率归一化标签 y_norm = clip(Target / σ_t, −clip, clip)，σ_t 为因果 EWM 波动率。

    只作用于训练 / inner holdout 标签；预测输出仍在 z 空间，Module 4 再乘 σ_eff^p 还原。
    """
    y = frame["Target"].to_numpy(dtype="float64") / frame[SIGMA_COL].to_numpy(dtype="float64")
    return np.clip(y, -clip, clip)


def _x(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return frame[cols].to_numpy(dtype="float32")


def _best_k(scores: dict[int, float]) -> int:
    return max(scores, key=lambda k: (scores[k], -k))


# ---------------------------------------------------------------------------
# A1. LightGBM
# ---------------------------------------------------------------------------
class LGBModel:
    name = "lgb"
    max_rounds = 2000
    step = 50
    params = dict(
        objective="huber", alpha=1.0,               # Huber δ = 1（目标已归一化，单位为 σ）
        learning_rate=0.02, max_depth=4, num_leaves=15,
        min_child_samples=2000, colsample_bytree=0.6,
        subsample=0.7, subsample_freq=1, reg_lambda=10.0,
        n_jobs=N_THREADS, verbose=-1, **LGB_SEED_PARAMS,
    )

    y_clip = GBDT_Y_CLIP

    def __init__(self, cols, seed: int = SEED):
        self.cols = cols
        self.seed = seed
        self.params = {**self.params, **{k: seed for k in LGB_SEED_PARAMS if k != "deterministic"
                                         and k != "force_row_wise"}}
        self.best_rounds = None
        self.model = None

    def _train(self, frame, rounds):
        import lightgbm as lgb
        ds = lgb.Dataset(_x(frame, self.cols), norm_target(frame, self.y_clip), free_raw_data=True)
        return lgb.train(self.params, ds, num_boost_round=rounds)

    def fit(self, tr, ho):
        set_global_seed(self.seed)
        m = self._train(tr, self.max_rounds)
        y_ho, x_ho = norm_target(ho, self.y_clip), _x(ho, self.cols)
        scores = {k: pearson(y_ho, m.predict(x_ho, num_iteration=k))
                  for k in range(self.step * 2, self.max_rounds + 1, self.step)}
        self.best_rounds = _best_k(scores)
        self.model = m
        return scores

    def refit(self, full):
        set_global_seed(self.seed)
        self.model = self._train(full, self.best_rounds)

    def predict(self, frame):
        return self.model.predict(_x(frame, self.cols), num_iteration=self.best_rounds)

    def importance(self) -> pd.Series:
        return pd.Series(self.model.feature_importance("gain"), index=self.cols)

    def state(self):
        return dict(model_str=self.model.model_to_string(), best_rounds=self.best_rounds, seed=self.seed)


# ---------------------------------------------------------------------------
# A2. CatBoost
# ---------------------------------------------------------------------------
class CatModel:
    name = "cat"
    max_rounds = 2000
    step = 50
    params = dict(
        loss_function="Huber:delta=1.0", learning_rate=0.03, depth=4,
        grow_policy="Depthwise", min_data_in_leaf=2000, rsm=0.6,
        l2_leaf_reg=10.0, bootstrap_type="Bernoulli", subsample=0.7,
        thread_count=N_THREADS, verbose=False, allow_writing_files=False,
        **CAT_SEED_PARAMS,
    )

    y_clip = GBDT_Y_CLIP

    def __init__(self, cols, seed: int = SEED):
        self.cols = cols
        self.seed = seed
        self.params = {**self.params, "random_seed": seed}
        self.best_rounds = None
        self.model = None

    def _train(self, frame, rounds):
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=rounds, **self.params)
        m.fit(_x(frame, self.cols), norm_target(frame, self.y_clip))
        return m

    def fit(self, tr, ho):
        set_global_seed(self.seed)
        m = self._train(tr, self.max_rounds)
        y_ho = norm_target(ho, self.y_clip)
        scores = {}
        for i, p in enumerate(m.staged_predict(_x(ho, self.cols), eval_period=self.step), 1):
            k = i * self.step
            if k >= self.step * 2:
                scores[k] = pearson(y_ho, p)
        self.best_rounds = _best_k(scores)
        self.model = m
        return scores

    def refit(self, full):
        set_global_seed(self.seed)
        self.model = self._train(full, self.best_rounds)

    def predict(self, frame):
        x = _x(frame, self.cols)
        if self.model.tree_count_ != self.best_rounds:    # fit 之后尚未 refit
            return self.model.predict(x, ntree_end=self.best_rounds)
        return self.model.predict(x)

    def importance(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(), index=self.cols)

    def state(self):
        return dict(model=self.model, best_rounds=self.best_rounds, seed=self.seed)


# ---------------------------------------------------------------------------
# A3. XGBoost（深度优先强正则 + Pseudo-Huber）
# ---------------------------------------------------------------------------
class XGBModel:
    name = "xgb"
    max_rounds = 2000
    step = 50
    y_clip = GBDT_Y_CLIP
    params = dict(
        objective="reg:pseudohubererror", huber_slope=1.0,   # slope = 1σ（目标已归一化）
        max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.6,
        min_child_weight=2000, reg_alpha=5.0, reg_lambda=20.0,
        tree_method="hist", grow_policy="depthwise", n_jobs=N_THREADS, verbosity=0,
        **XGB_SEED_PARAMS,
    )

    def __init__(self, cols, seed: int = SEED):
        self.cols = cols
        self.seed = seed
        self.params = {**self.params, "random_state": seed, "seed": seed}
        self.best_rounds = None
        self.model = None

    def _train(self, frame, rounds):
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=rounds, **self.params)
        m.fit(_x(frame, self.cols), norm_target(frame, self.y_clip))
        return m

    def fit(self, tr, ho):
        set_global_seed(self.seed)
        m = self._train(tr, self.max_rounds)
        y_ho, x_ho = norm_target(ho, self.y_clip), _x(ho, self.cols)
        scores = {k: pearson(y_ho, m.predict(x_ho, iteration_range=(0, k)))
                  for k in range(self.step * 2, self.max_rounds + 1, self.step)}
        self.best_rounds = _best_k(scores)
        self.model = m
        return scores

    def refit(self, full):
        set_global_seed(self.seed)
        self.model = self._train(full, self.best_rounds)

    def predict(self, frame):
        return self.model.predict(_x(frame, self.cols), iteration_range=(0, self.best_rounds))

    def importance(self) -> pd.Series:
        g = self.model.get_booster().get_score(importance_type="total_gain")
        return pd.Series([g.get(f"f{i}", 0.0) for i in range(len(self.cols))], index=self.cols)

    def state(self):
        return dict(model_json=self.model.get_booster().save_raw("json"), best_rounds=self.best_rounds,
                    seed=self.seed)


# ---------------------------------------------------------------------------
# B. Ridge
# ---------------------------------------------------------------------------
class RidgeModel:
    name = "ridge"
    alphas = [1e1, 1e2, 1e3, 1e4, 1e5]
    y_clip = Y_CLIP

    def __init__(self, cols, seed: int = SEED):   # 确定性模型，seed 不起作用
        self.cols = cols
        self.seed = seed
        self.alpha = None

    def _prep_fit(self, frame):
        from sklearn.preprocessing import StandardScaler
        x = np.nan_to_num(_x(frame, self.cols).astype("float64"), nan=0.0)  # 0 = 因果 z-score 的中心
        self.lo, self.hi = np.percentile(x, [1, 99], axis=0)               # 只用训练折
        self.scaler = StandardScaler().fit(np.clip(x, self.lo, self.hi))   # 只用训练折
        return self._prep(frame)

    def _prep(self, frame):
        x = np.nan_to_num(_x(frame, self.cols).astype("float64"), nan=0.0)
        return self.scaler.transform(np.clip(x, self.lo, self.hi))

    def _train(self, frame, alpha):
        from sklearn.linear_model import Ridge
        x = self._prep_fit(frame)
        return Ridge(alpha=alpha).fit(x, norm_target(frame, self.y_clip))

    def fit(self, tr, ho):
        scores = {}
        y_ho = norm_target(ho, self.y_clip)
        for a in self.alphas:
            m = self._train(tr, a)
            scores[a] = pearson(y_ho, m.predict(self._prep(ho)))
        self.alpha = max(scores, key=lambda a: (scores[a], a))
        self.model = self._train(tr, self.alpha)
        return scores

    def refit(self, full):
        self.model = self._train(full, self.alpha)

    def predict(self, frame):
        return self.model.predict(self._prep(frame))

    def state(self):
        return dict(model=self.model, scaler=self.scaler, lo=self.lo, hi=self.hi, alpha=self.alpha,
                    cols=self.cols)


class RegimeRidgeModel(RidgeModel):
    """低维交互专家：只用 REGIME_COLS 的 12 个特征，α 网格偏向强正则。
    预处理（折内 Winsorize + StandardScaler）与训练方式与 RidgeModel 相同。"""
    name = "regime_ridge"
    alphas = [1e3, 1e4, 1e5, 5e5]

    def __init__(self, cols, seed: int = SEED):
        missing = [c for c in REGIME_COLS if c not in cols]
        assert not missing, f"regime_ridge 缺少特征: {missing}"
        super().__init__(list(REGIME_COLS), seed)


# ---------------------------------------------------------------------------
# C. 1D-CNN + GRU，负 Pearson 损失
# ---------------------------------------------------------------------------
def neg_pearson_loss(pred, target, eps: float = 1e-8):
    """L = −ρ(pred, target)。对预测的平移与缩放不变，与竞赛指标完全一致。"""
    p = pred - pred.mean()
    t = target - target.mean()
    return -(p * t).sum() / (p.norm() * t.norm() + eps)


def _build_net(n_feat: int, hidden: int = 32, dropout: float = 0.2):
    import torch.nn as nn

    class CNNGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(n_feat, hidden, kernel_size=3)       # 输入左侧补零 → 因果卷积
            self.act = nn.GELU()
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)
            self.skip = nn.Linear(n_feat, 1)                            # 最后一根的线性捷径（NLinear 思想）

        def forward(self, x):                                           # x: (B, L, F)
            h = nn.functional.pad(x.transpose(1, 2), (2, 0))           # 只在左侧（过去）补齐
            h = self.act(self.conv(h)).transpose(1, 2)                  # (B, L, H)
            _, hn = self.gru(h)
            return self.head(self.drop(hn[-1])).squeeze(-1) + self.skip(x[:, -1]).squeeze(-1)

    return CNNGRU()


class NNModel:
    """序列窗口在原始拼接表的行号上取：样本 i 的输入是第 i−L+1 … i 行的特征，
    全部是 ≤ i 的历史行，所以不会看到未来。"""
    name = "nn"
    seq_len = 16
    batch = 2048
    max_epochs = 12
    lr = 1e-3
    weight_decay = 1e-4

    def __init__(self, cols, table: pd.DataFrame, seed: int = SEED):
        import torch
        torch.set_num_threads(N_THREADS)
        self.cols = cols
        self.seed = seed
        # 整张拼接表的特征矩阵（NaN→0），按行号取窗口
        self.X = torch.from_numpy(np.nan_to_num(_x(table, cols), nan=0.0))
        self.row_of = pd.Series(np.arange(len(table)), index=table["Timestamp"].values)
        self.best_epoch = None
        self.net = None

    def _windows(self, rows):
        import torch
        rows = torch.as_tensor(np.array(rows), dtype=torch.long)
        offs = torch.arange(-self.seq_len + 1, 1)
        idx = (rows[:, None] + offs[None, :]).clamp(min=0)
        return self.X[idx]                                               # (B, L, F)

    def _rows(self, frame):
        return self.row_of.loc[frame["Timestamp"].values].to_numpy()

    def _predict_rows(self, net, rows):
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(rows), 8192):
                out.append(net(self._windows(rows[s:s + 8192])).numpy())
        return np.concatenate(out).astype("float64")

    def fit(self, tr, ho):
        import torch
        set_global_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        rows = self._rows(tr)
        y = torch.from_numpy(norm_target(tr, NN_Y_CLIP).astype("float32"))
        ho_rows, y_ho = self._rows(ho), norm_target(ho, NN_Y_CLIP)
        net = _build_net(len(self.cols))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scores, best_state, n = {}, None, len(rows)
        for ep in range(1, self.max_epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n - self.batch + 1, self.batch):
                b = perm[s:s + self.batch]
                loss = neg_pearson_loss(net(self._windows(rows[b.numpy()])), y[b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            scores[ep] = pearson(y_ho, self._predict_rows(net, ho_rows))
            if scores[ep] >= max(scores.values()):
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        self.best_epoch = _best_k(scores)
        net.load_state_dict(best_state)
        self.net = net
        return scores

    def refit(self, full):
        """不重训：保留 inner holdout 上最佳 epoch 的权重（NN 训练成本高，且
        早停权重本身就是用 holdout 选出的）。"""
        return None

    def predict(self, frame):
        return self._predict_rows(self.net, self._rows(frame))

    def state(self):
        buf = io.BytesIO()
        import torch
        torch.save(self.net.state_dict(), buf)
        return dict(state_dict=buf.getvalue(), best_epoch=self.best_epoch,
                    seq_len=self.seq_len, n_feat=len(self.cols), seed=self.seed)
