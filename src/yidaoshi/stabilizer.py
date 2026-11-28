"""Python twin of web/stabilizer.js (decision 0006), used by the desktop live demo and tested
against the JavaScript version."""

from __future__ import annotations

import math

import numpy as np


class Stabilizer:
    def __init__(self, tau_ms: float = 150.0, min_prob: float = 0.6, hold_ms: float = 400.0):
        self.tau_ms, self.min_prob, self.hold_ms = tau_ms, min_prob, hold_ms
        self.reset()

    def reset(self) -> None:
        self.p = None
        self.last_t = None
        self.candidate = None
        self.since = None
        self.committed = 0

    def update(self, probs, t_ms: float) -> dict:
        if probs is None:
            self.reset()
            return {"committed": 0, "smoothed": None, "progress": 0.0}
        probs = np.asarray(probs, dtype=float)
        if self.p is None:
            self.p = probs.copy()
        else:
            a = 1.0 - math.exp(-(t_ms - self.last_t) / self.tau_ms)
            self.p = self.p + a * (probs - self.p)
        self.last_t = t_ms
        best = int(np.argmax(self.p))
        leader = best if self.p[best] >= self.min_prob else 0
        if leader != self.candidate:
            self.candidate, self.since = leader, t_ms
        held = t_ms - self.since
        if held >= self.hold_ms:
            self.committed = leader
        progress = 0.0 if leader == 0 else min(1.0, held / self.hold_ms)
        return {"committed": self.committed, "smoothed": self.p, "leader": leader,
                "progress": progress}  # fmt: skip
