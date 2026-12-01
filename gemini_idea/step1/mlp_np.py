"""
numpy 手写 MLP (mlp_np.py)：支持 dropout、AdamW、MSE / Pearson 相关性损失。
（本环境无法安装 torch，sklearn 的 MLPRegressor 又不支持 dropout 与自定义损失，所以手推反向传播。）
接口与 train.py 的其他模型一致：fit(X, y) / predict(X) / best_iters；fixed_rounds 不为 None 时用全部数据训练固定 epoch 数。
协议同前：inner holdout 末 10%（隔 97 行），每 epoch 算 holdout Pearson ρ，≥ min_epochs 后取最优、patience 轮无提升即止，保存最优 epoch 权重。
"""
from __future__ import annotations

import numpy as np

import models as M
from cv import pearson
from xgb_mlp import stop_point

F32 = np.float32


def loss_grad(pred: np.ndarray, y: np.ndarray, kind: str):
    """返回 (loss, dLoss/dpred)。kind: mse | corr（−Pearson ρ）| corr_mse（−ρ + 0.5·标准化后的 MSE 辅助项）。"""
    n = len(pred)
    if kind == "mse":
        d = pred - y
        return float((d ** 2).mean()), 2.0 * d / n
    pc, yc = pred - pred.mean(), y - y.mean()
    sp, sy = np.sqrt((pc ** 2).sum()) + 1e-12, np.sqrt((yc ** 2).sum()) + 1e-12
    r = float((pc * yc).sum() / (sp * sy))
    g = -(yc / (sp * sy) - r * pc / sp ** 2)               # d(−r)/dpred
    if kind == "corr":
        return -r, g
    if kind == "corr_mse":
        d = pred - y
        return -r + 0.5 * float((d ** 2).mean()), g + 0.5 * 2.0 * d / n
    raise ValueError(kind)


class _Net:
    def __init__(self, d_in, hidden, seed):
        rng = np.random.default_rng(seed)
        dims = [d_in, *hidden, 1]
        self.W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(F32) for a, b in zip(dims[:-1], dims[1:])]
        self.W[-1] *= F32(0.1)
        self.b = [np.zeros(b, F32) for b in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
        self.rng = rng

    def forward(self, X, p_drop=0.0, train=False):
        h, cache = X, []
        for l in range(len(self.W) - 1):
            r = np.maximum(h @ self.W[l] + self.b[l], 0)
            mask = None
            if train and p_drop > 0:
                mask = ((self.rng.random(r.shape) >= p_drop) / (1 - p_drop)).astype(F32)
            cache.append((h, r, mask))
            h = r * mask if mask is not None else r
        out = (h @ self.W[-1] + self.b[-1])[:, 0]
        return out, cache, h

    def backward(self, dout, cache, h_last):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        dout = dout.astype(self.W[-1].dtype)[:, None]
        gW[-1], gb[-1] = h_last.T @ dout, dout.sum(0)
        dh = dout @ self.W[-1].T
        for l in range(len(self.W) - 2, -1, -1):
            h_in, r, mask = cache[l]
            if mask is not None:
                dh = dh * mask
            dz = dh * (r > 0)
            gW[l], gb[l] = h_in.T @ dz, dz.sum(0)
            if l:
                dh = dz @ self.W[l].T
        return gW + gb

    def step(self, grads, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh, vh = self.m[i] / (1 - b1 ** self.t), self.v[i] / (1 - b2 ** self.t)
            if i < len(self.W) and wd:
                p *= F32(1 - lr * wd)                      # AdamW：权重衰减只作用于权重矩阵
            p -= (lr * mh / (np.sqrt(vh) + eps)).astype(F32)

    def predict(self, X, chunk=65536):
        return np.concatenate([self.forward(X[i:i + chunk])[0] for i in range(0, len(X), chunk)]).astype(float)

    def snapshot(self):
        return [p.copy() for p in self.W + self.b]

    def restore(self, snap):
        k = len(self.W)
        self.W, self.b = [p.copy() for p in snap[:k]], [p.copy() for p in snap[k:]]


class MLPNP:
    def __init__(self, seeds=M.SEEDS, hidden=(128, 64), dropout=0.3, loss="corr", lr=1e-3, wd=1e-4, batch=4096,
                 max_epochs=40, patience=5, min_epochs=3, fixed_rounds=None):
        self.seeds, self.hidden, self.dropout, self.loss = list(seeds), tuple(hidden), dropout, loss
        self.lr, self.wd, self.batch = lr, wd, batch
        self.max_epochs, self.patience, self.min_epochs, self.fixed_rounds = max_epochs, patience, min_epochs, fixed_rounds
        self.nets, self.best_iters = [], []

    def _epoch(self, net, X, y):
        idx = net.rng.permutation(len(X))
        for i in range(0, len(X), self.batch):
            b = idx[i:i + self.batch]
            if len(b) < 64:
                continue
            out, cache, h = net.forward(X[b], self.dropout, train=True)
            _, d = loss_grad(out.astype(float), y[b], self.loss)
            net.step(net.backward(d, cache, h), self.lr, self.wd)

    def fit(self, X, y):
        X = np.asarray(X, F32)
        y = np.asarray(y, float)
        fixed = self.fixed_rounds is not None
        tr, ho = (np.arange(len(X)), None) if fixed else M.inner_split(len(X))
        self.nets, self.best_iters = [], []
        for s in self.seeds:
            net = _Net(X.shape[1], self.hidden, s)
            if fixed:
                for _ in range(self.fixed_rounds):
                    self._epoch(net, X[tr], y[tr])
                self.best_iters.append(int(self.fixed_rounds))
            else:
                hist, snap, best = [], None, -np.inf
                for ep in range(1, self.max_epochs + 1):
                    self._epoch(net, X[tr], y[tr])
                    hist.append(pearson(y[ho], net.predict(X[ho])))
                    if ep >= self.min_epochs and hist[-1] > best:
                        best, snap = hist[-1], net.snapshot()
                    if stop_point(hist, self.min_epochs, self.patience)[1] is not None:
                        break
                if snap is not None:
                    net.restore(snap)
                self.best_iters.append(int(stop_point(hist, self.min_epochs, self.patience)[0]))
            self.nets.append(net)
        return self

    def predict(self, X):
        X = np.asarray(X, F32)
        return np.mean([n.predict(X) for n in self.nets], axis=0)


def _gradcheck():
    """数值梯度校验：两种损失、带 dropout 关闭，相对误差应 < 1e-3。"""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 6)).astype(np.float64)
    y = rng.standard_normal(40)
    for kind in ("mse", "corr", "corr_mse"):
        net = _Net(6, (5, 4), 1)
        net.W = [w.astype(np.float64) for w in net.W]
        net.b = [b.astype(np.float64) for b in net.b]

        def f():
            out = net.forward(X.astype(np.float64))[0]
            return loss_grad(out, y, kind)[0]
        out, cache, h = net.forward(X)
        _, d = loss_grad(out, y, kind)
        net_g = net.backward(d.astype(np.float64), cache, h)
        worst = 0.0
        for pi, (p, g) in enumerate(zip(net.W + net.b, net_g)):
            scale = max(np.abs(q).max() for q in net_g) + 1e-12   # 按全局梯度尺度归一（corr 下末层偏置梯度恒为 0）
            it = np.nditer(p, flags=["multi_index"])
            for _ in range(min(6, p.size)):
                i = it.multi_index
                old = p[i]
                p[i] = old + 1e-5; fp = f()
                p[i] = old - 1e-5; fm = f()
                p[i] = old
                num = (fp - fm) / 2e-5
                worst = max(worst, abs(num - g[i]) / scale)
                it.iternext()
        print(f"gradcheck {kind}: 最大相对误差 {worst:.2e}")
        assert worst < 1e-3


if __name__ == "__main__":
    _gradcheck()
