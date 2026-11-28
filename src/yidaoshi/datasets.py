"""Assemble train / val / test sets: real HaGRID hands + synthesised 7 and 9.

Every split stays person-disjoint, including the synthetic hands: the 7s and 9s of the test set
are edits of *test-split* people's hands, so no person's palm appears in two splits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SEED
from .data import landmarks, load
from .features import canonicalize
from .synth import BASES, MAX_PITCH_DEG, MAX_YAW_DEG, BoneBank, _rotate_project, synthesize

# How many real hands per number in training (balanced), and per "none" gesture.
PER_NUMBER = 20_000
PER_NONE_GESTURE = 4_000
SYNTH_PER_NUMBER = 20_000


@dataclass
class HandSet:
    lm: np.ndarray  # (N, 21, 2) image-convention landmarks
    y: np.ndarray  # (N,) class index (0 = none, k = number k)
    source: np.ndarray  # (N,) "real" or "synth"
    user: np.ndarray  # (N,) person id (bootstrap unit)
    gesture: np.ndarray  # (N,) HaGRID gesture, or "synth_<k>"
    meta: pd.DataFrame | None = None  # age / gender / race, real rows only

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, m: np.ndarray) -> HandSet:
        meta = self.meta[m].reset_index(drop=True) if self.meta is not None else None
        return HandSet(self.lm[m], self.y[m], self.source[m], self.user[m], self.gesture[m], meta)


def concat(*sets: HandSet) -> HandSet:
    metas = [s.meta if s.meta is not None else pd.DataFrame(index=range(len(s))) for s in sets]
    return HandSet(
        np.concatenate([s.lm for s in sets]), np.concatenate([s.y for s in sets]),
        np.concatenate([s.source for s in sets]), np.concatenate([s.user for s in sets]),
        np.concatenate([s.gesture for s in sets]), pd.concat(metas, ignore_index=True),
    )  # fmt: skip


def _real(df: pd.DataFrame) -> HandSet:
    return HandSet(
        landmarks(df), df["number"].to_numpy(np.int64), np.full(len(df), "real"),
        df["user_id"].astype(str).to_numpy(), df["gesture"].to_numpy(),
        df[["age", "gender", "race"]].reset_index(drop=True),
    )  # fmt: skip


def balanced_real(df: pd.DataFrame, per_number: int, per_none: int, seed: int) -> pd.DataFrame:
    parts = []
    for number, g in df.groupby("number"):
        if number == 0:
            for _, gg in g.groupby("gesture"):
                parts.append(gg.sample(min(per_none, len(gg)), random_state=seed))
        else:
            # spread evenly over the gestures that make this number (e.g. peace and two_up)
            gestures = list(g.groupby("gesture"))
            k = per_number // len(gestures)
            for _, gg in gestures:
                parts.append(gg.sample(min(k, len(gg)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def synthetic(df: pd.DataFrame, recipe: str, n: int, bank: BoneBank, seed: int) -> HandSet:
    rng = np.random.default_rng(seed)
    bases = df[df.gesture.isin(BASES[recipe])]
    pick = bases.sample(n, replace=len(bases) < n, random_state=seed)
    lm = synthesize(canonicalize(landmarks(pick)), recipe, bank, rng)
    return HandSet(lm, np.full(n, int(recipe)), np.full(n, "synth"),
                   pick["user_id"].astype(str).to_numpy(), np.full(n, f"synth_{recipe}"))  # fmt: skip


def bone_bank(df: pd.DataFrame) -> BoneBank:
    return BoneBank.from_open_hands(canonicalize(landmarks(df[df.gesture == "palm"])), seed=SEED)


def build_split(split: str, synth_recipes=("7", "9"), drop_real: tuple[int, ...] = (),
                per_number: int | None = None, per_none: int | None = None,
                synth_n: int | None = None, bank: BoneBank | None = None,
                seed: int = SEED) -> HandSet:  # fmt: skip
    """Real hands of one split (+ synthetic ones edited from the same split's people).

    Train is class-balanced; val and test keep every real hand (``per_*=None``), so their
    scores reflect HaGRID's natural mix, and get as many synthetic 7s / 9s as the average
    real number has.
    """
    df = load(split)
    bank = bank or bone_bank(load("train"))
    df_real = df[~df.number.isin(drop_real)]
    if per_number is not None:
        df_real = balanced_real(df_real, per_number, per_none or per_number, seed)
    real = _real(df_real.reset_index(drop=True))
    if synth_n is None:
        counts = df[df.number > 0].number.value_counts()
        synth_n = int(counts.mean())
    synth = [synthetic(df, r, synth_n, bank, seed + int(r)) for r in synth_recipes]
    return concat(real, *synth)


def tilt_jitter(lm: np.ndarray, rng: np.random.Generator, jitter: float = 0.015) -> np.ndarray:
    """Training augmentation applied to real *and* synthetic hands alike, with the same rotation
    range as the synthesis, so that "seen side-on" or "has been jittered" can never become a
    shortcut for "is a synthetic 7 or 9"."""
    c = canonicalize(lm).astype(np.float64)
    p3 = np.concatenate([c, np.zeros((len(c), 21, 1))], 2)
    out = _rotate_project(p3, rng, np.radians(MAX_PITCH_DEG), np.radians(MAX_YAW_DEG))
    out += rng.normal(0, jitter, out.shape).astype(np.float32)
    out[..., 1] *= -1.0
    return out
