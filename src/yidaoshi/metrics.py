"""Scores with uncertainty: everything is bootstrapped over *people*, not hands.

The test set has ~4,100 people and ~38 hands each. Hands of one person are not independent
(same hand, same camera), so resampling hands would make the intervals too narrow.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .config import CLASSES, N_CLASSES


def accuracy(y, p) -> float:
    return float((np.asarray(y) == np.asarray(p)).mean())


def macro_f1(y, p) -> float:
    """Mean F1 over the classes present in ``y`` (a class with no example cannot be scored)."""
    return float(f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0))


def per_class_recall(y, p) -> dict[str, float]:
    out = {}
    for k, name in enumerate(CLASSES):
        m = np.asarray(y) == k
        if m.any():
            out[name] = float((np.asarray(p)[m] == k).mean())
    return out


def confusion(y, p) -> np.ndarray:
    return confusion_matrix(y, p, labels=list(range(N_CLASSES)))


def bootstrap_by_person(y, p, people, metric=accuracy, n: int = 1000, seed: int = 0,
                        alpha: float = 0.05) -> tuple[float, float, float]:  # fmt: skip
    """(estimate, low, high): percentile interval from resampling whole people."""
    y, p, people = np.asarray(y), np.asarray(p), np.asarray(people)
    uniq, inv = np.unique(people, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return metric(y, p), float(lo), float(hi)


def paired_difference(y, p_a, p_b, people, n: int = 1000, seed: int = 0):
    """Accuracy of B minus A with a person-level paired bootstrap interval."""
    y, p_a, p_b, people = map(np.asarray, (y, p_a, p_b, people))
    uniq, inv = np.unique(people, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    a_ok, b_ok = (p_a == y).astype(float), (p_b == y).astype(float)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        diffs.append(b_ok[idx].mean() - a_ok[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(b_ok.mean() - a_ok.mean()), float(lo), float(hi)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-class confidence."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)
