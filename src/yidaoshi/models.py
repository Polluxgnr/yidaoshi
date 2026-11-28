"""Candidate classifiers, from a hand-written rule to a small neural network.

All of them read the same features (``features.featurize``) except the rule, which only counts
straight fingers, the way a Western hand counts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import N_CLASSES, SEED
from .features import FEATURE_NAMES

STRAIGHT = [
    FEATURE_NAMES.index(f"straight_{f}") for f in ("thumb", "index", "middle", "ring", "pinky")
]
REACH = [FEATURE_NAMES.index(f"reach_{f}") for f in ("thumb", "index", "middle", "ring", "pinky")]


class FingerCountRule:
    """Baseline: count the straight, outstretched fingers, as one counts on a Western hand.

    0 fingers -> 10 (fist), k fingers -> k. It cannot express 6, 7, 8 or 9 by design, which is
    the point: it shows how much of the task is a *convention* rather than counting.
    """

    def __init__(self, straight: float = 0.9, reach: float = 1.25):
        self.straight, self.reach = straight, reach

    def fit(self, X, y):
        return self

    def predict(self, X):
        up = (X[:, STRAIGHT] > self.straight) & (X[:, REACH] > self.reach)
        k = up.sum(1)
        return np.where(k == 0, 10, k)


def logistic() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))


def boosted_trees() -> object:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED)  # fmt: skip


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden=(96, 48), n_out: int = N_CLASSES, dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass
class MLPClassifier:
    """Standardise -> small MLP. Augmentation happens on landmarks before featurising, so the
    trainer takes a callable that returns a fresh augmented (X, y) each epoch."""

    hidden: tuple = (96, 48)
    epochs: int = 30
    lr: float = 3e-3
    batch: int = 512
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    seed: int = SEED

    def fit(self, X, y, X_val=None, y_val=None, epoch_data=None, log=print):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-6
        self.model_ = MLP(X.shape[1], self.hidden)
        opt = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        steps = self.epochs * int(np.ceil(len(X) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        counts = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
        w = torch.tensor(len(y) / (N_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=self.label_smoothing)
        for ep in range(self.epochs):
            t0 = time.time()
            Xe, ye = (X, y) if epoch_data is None else epoch_data(ep)
            Xt = torch.from_numpy(((Xe - self.mean_) / self.std_).astype(np.float32))
            yt = torch.from_numpy(ye.astype(np.int64))
            self.model_.train()
            order = rng.permutation(len(Xt))
            total = 0.0
            for i in range(0, len(order), self.batch):
                idx = order[i : i + self.batch]
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            msg = f"  epoch {ep + 1:2d}/{self.epochs} loss {total / len(Xt):.4f}"
            if X_val is not None:
                msg += f"  val acc {(self.predict(X_val) == y_val).mean():.4f}"
            if ep % 5 == 4 or ep == self.epochs - 1:
                log(msg + f" ({time.time() - t0:.1f}s)")
        return self

    @torch.no_grad()
    def logits(self, X):
        self.model_.eval()
        X = X[:, : len(self.mean_)]  # a model trained on the coordinates only ignores the rest
        Z = (X - self.mean_) / self.std_
        return self.model_(torch.from_numpy(Z.astype(np.float32))).numpy()

    def predict_proba(self, X, temperature: float = 1.0):
        z = self.logits(X) / temperature
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.logits(X).argmax(1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model_.parameters())
