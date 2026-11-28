"""
Module 3：异构模型定义 (Heterogeneous models)
=============================================

所有模型都实现同一接口::

    m = Model(feature_cols)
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

A. LightGBM / CatBoost：Huber 损失，max_depth 4，大叶子样本数，列采样 0.6，
   用来压制金融数据里的噪声过拟合。
B. Ridge：折内 1% / 99% 分位 Winsorize + 折内 StandardScaler（只在训练折上拟合），
   高偏差低方差，捕捉线性结构。
C. 1D-CNN + GRU（+ NLinear 线性跳连）：输入过去 16 根 K 线的特征序列。
   Phase 4：损失为**96 步局部窗口内的负 Pearson 均值**（Windowed Local IC Loss）。
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from gemini_idea.config import CAT_SEED_PARAMS, LGB_SEED_PARAMS, SEED, set_global_seed
from gemini_idea.cv import pearson

N_THREADS = 4
SIGMA_COL = "aux_sigma_ewm1d"
Y_CLIP = 8.0   # 归一化目标的常数截断（只作用于训练标签）


def norm_target(frame: pd.DataFrame) -> np.ndarray:
    y = frame["Target"].to_numpy(dtype="float64") / frame[SIGMA_COL].to_numpy(dtype="float64")
    return np.clip(y, -Y_CLIP, Y_CLIP)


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

    def __init__(self, cols):
        self.cols = cols
        self.best_rounds = None
        self.model = None

    def _train(self, frame, rounds):
        import lightgbm as lgb
        ds = lgb.Dataset(_x(frame, self.cols), norm_target(frame), free_raw_data=True)
        return lgb.train(self.params, ds, num_boost_round=rounds)

    def fit(self, tr, ho):
        set_global_seed(SEED)
        m = self._train(tr, self.max_rounds)
        y_ho, x_ho = norm_target(ho), _x(ho, self.cols)
        scores = {k: pearson(y_ho, m.predict(x_ho, num_iteration=k))
                  for k in range(self.step * 2, self.max_rounds + 1, self.step)}
        self.best_rounds = _best_k(scores)
        self.model = m
        return scores

    def refit(self, full):
        set_global_seed(SEED)
        self.model = self._train(full, self.best_rounds)

    def predict(self, frame):
        return self.model.predict(_x(frame, self.cols), num_iteration=self.best_rounds)

    def importance(self) -> pd.Series:
        return pd.Series(self.model.feature_importance("gain"), index=self.cols)

    def state(self):
        return dict(model_str=self.model.model_to_string(), best_rounds=self.best_rounds)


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

    def __init__(self, cols):
        self.cols = cols
        self.best_rounds = None
        self.model = None

    def _train(self, frame, rounds):
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=rounds, **self.params)
        m.fit(_x(frame, self.cols), norm_target(frame))
        return m

    def fit(self, tr, ho):
        set_global_seed(SEED)
        m = self._train(tr, self.max_rounds)
        y_ho = norm_target(ho)
        scores = {}
        for i, p in enumerate(m.staged_predict(_x(ho, self.cols), eval_period=self.step), 1):
            k = i * self.step
            if k >= self.step * 2:
                scores[k] = pearson(y_ho, p)
        self.best_rounds = _best_k(scores)
        self.model = m
        return scores

    def refit(self, full):
        set_global_seed(SEED)
        self.model = self._train(full, self.best_rounds)

    def predict(self, frame):
        x = _x(frame, self.cols)
        if self.model.tree_count_ != self.best_rounds:    # fit 之后尚未 refit
            return self.model.predict(x, ntree_end=self.best_rounds)
        return self.model.predict(x)

    def importance(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(), index=self.cols)

    def state(self):
        return dict(model=self.model, best_rounds=self.best_rounds)


# ---------------------------------------------------------------------------
# B. Ridge
# ---------------------------------------------------------------------------
class RidgeModel:
    name = "ridge"
    alphas = [1e1, 1e2, 1e3, 1e4, 1e5]

    def __init__(self, cols):
        self.cols = cols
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
        return Ridge(alpha=alpha).fit(x, norm_target(frame))

    def fit(self, tr, ho):
        scores = {}
        y_ho = norm_target(ho)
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
        return dict(model=self.model, scaler=self.scaler, lo=self.lo, hi=self.hi, alpha=self.alpha)


# ---------------------------------------------------------------------------
# C. 1D-CNN + GRU，负 Pearson 损失
# ---------------------------------------------------------------------------
LOCAL_WIN = 96          # Phase 4：局部相关窗口 = 96 根（24 小时）


def neg_pearson_loss(pred, target, eps: float = 1e-8):
    """全局版本：L = −ρ(pred, target)。保留作对照，训练已改用 local_neg_pearson_loss。"""
    p = pred - pred.mean()
    t = target - target.mean()
    return -(p * t).sum() / (p.norm() * t.norm() + eps)


def local_neg_pearson_loss(pred, target, win: int = LOCAL_WIN, eps: float = 1e-8):
    """Phase 4：Windowed Local IC Loss。

    pred / target 由若干段**时间上连续**的 win 根样本首尾拼接而成（长度 = n_chunks × win）。
    每段内部各自去均值、计算 Pearson，再对各段取平均：

        L = −mean_c ρ(pred_c, target_c)

    在随机打乱的全局 batch 上算 ρ 时，模型可以靠"区分牛熊 / 高低波动时段"
    （跨时段的均值与方差差异）拿到相关性；局部窗口内去均值后这部分被消除，
    模型只能靠同一天内的相对排序得分。
    """
    p = pred.view(-1, win)
    t = target.view(-1, win)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    rho = (p * t).sum(dim=1) / (p.norm(dim=1) * t.norm(dim=1) + eps)
    return -rho.mean()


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
            # NLinear / DLinear 式线性残差跳连：最后一个时间步的特征直接线性映射到输出。
            # 即使 CNN-GRU 分支在强噪声下梯度很弱，这条线性通路仍能提供稳定梯度，
            # 防止训练在第 1 个 epoch 就坍缩到常数输出。
            self.skip = nn.Linear(n_feat, 1)

        def forward(self, x):                                           # x: (B, L, F)
            h = nn.functional.pad(x.transpose(1, 2), (2, 0))           # 只在左侧（过去）补齐
            h = self.act(self.conv(h)).transpose(1, 2)                  # (B, L, H)
            _, hn = self.gru(h)
            gru_head = self.head(self.drop(hn[-1])).squeeze(-1)
            return gru_head + self.skip(x[:, -1]).squeeze(-1)          # out = gru_head + linear_skip(x[:, -1])

    return CNNGRU()


class NNModel:
    """序列窗口在原始拼接表的行号上取：样本 i 的输入是第 i−L+1 … i 行的特征，
    全部是 ≤ i 的历史行，所以不会看到未来。"""
    name = "nn"
    seq_len = 16
    local_win = LOCAL_WIN
    chunks_per_batch = 32           # 每个 batch = 32 段 × 96 根 = 3,072 个样本
    max_epochs = 12
    lr = 1e-3
    weight_decay = 1e-4

    def __init__(self, cols, table: pd.DataFrame):
        import torch
        torch.set_num_threads(N_THREADS)
        self.cols = cols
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
        set_global_seed(SEED)
        gen = torch.Generator().manual_seed(SEED)
        rows = self._rows(tr)
        y = torch.from_numpy(norm_target(tr).astype("float32"))
        ho_rows, y_ho = self._rows(ho), norm_target(ho)
        net = _build_net(len(self.cols))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scores, best_state, n = {}, None, len(rows)
        W = self.local_win
        offs = torch.arange(W)
        for ep in range(1, self.max_epochs + 1):
            net.train()
            # 每个 epoch：随机起点偏移 → 把训练段切成不重叠的连续 96 根小段 → 打乱小段顺序。
            # tr 是时间上连续的一段（行号连续），所以每个小段都是真实连续的 24 小时。
            shift = int(torch.randint(0, W, (1,), generator=gen))
            starts = torch.arange(shift, n - W + 1, W)
            starts = starts[torch.randperm(len(starts), generator=gen)]
            for s in range(0, len(starts) - self.chunks_per_batch + 1, self.chunks_per_batch):
                pos = (starts[s:s + self.chunks_per_batch, None] + offs[None, :]).reshape(-1)
                loss = local_neg_pearson_loss(net(self._windows(rows[pos.numpy()])), y[pos], W)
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
                    seq_len=self.seq_len, n_feat=len(self.cols))
