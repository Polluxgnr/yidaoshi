"""From 21 landmarks to a hand *shape*: canonical frame + a few interpretable measurements.

The same code exists in JavaScript (``web/features.js``) for the live demo, and a parity test
(``tests/test_web_parity.py``) checks both give identical numbers. Keep them in sync.

Canonical frame (decision 0003). A number is a hand shape, so everything else is removed:
  1. position: the wrist moves to the origin;
  2. size: divided by the palm size (mean wrist-to-knuckle distance of the four fingers);
  3. rotation: turned so the palm axis (wrist -> middle knuckle) points up (+y);
  4. side: mirrored so the index knuckle is to the right of the little-finger knuckle.
     In a 2D image a left palm and a right hand's back are mirror images, so this one flip
     folds left/right hands *and* palm/back views into one, halving what the model must learn.
Image coordinates have y pointing down; the canonical frame has y pointing up.
"""

from __future__ import annotations

import numpy as np

from .config import FINGERS, INDEX, MIDDLE, PINKY, RING, THUMB, WRIST

KNUCKLES = (INDEX[0], MIDDLE[0], RING[0], PINKY[0])  # 5, 9, 13, 17
TIPS = (THUMB[3], INDEX[3], MIDDLE[3], RING[3], PINKY[3])  # 4, 8, 12, 16, 20
EPS = 1e-6


def canonicalize(lm: np.ndarray) -> np.ndarray:
    """(N, 21, 2) image landmarks -> (N, 21, 2) canonical landmarks."""
    p = np.asarray(lm, dtype=np.float64).copy()
    p[..., 1] *= -1.0  # y up
    p -= p[:, WRIST : WRIST + 1]
    size = np.linalg.norm(p[:, KNUCKLES], axis=-1).mean(axis=1)
    p /= np.maximum(size, EPS)[:, None, None]
    axis = p[:, MIDDLE[0]]
    ang = np.arctan2(axis[:, 0], axis[:, 1])  # angle from +y, clockwise positive
    c, s = np.cos(ang), np.sin(ang)
    x, y = p[..., 0].copy(), p[..., 1].copy()
    p[..., 0] = c[:, None] * x - s[:, None] * y
    p[..., 1] = s[:, None] * x + c[:, None] * y
    flip = p[:, INDEX[0], 0] < p[:, PINKY[0], 0]
    p[flip, :, 0] *= -1.0
    return p.astype(np.float32)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cosine of the angle at b in the polyline a-b-c (1 = straight, -1 = folded back)."""
    u, v = a - b, c - b
    return -(u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + EPS)


FEATURE_NAMES: list[str] = (
    [f"{a}{i}" for i in range(21) for a in "xy"]
    + [f"straight_{f}" for f in FINGERS]
    + [f"reach_{f}" for f in FINGERS]
    + [f"bend1_{f}" for f in FINGERS]
    + [f"bend2_{f}" for f in FINGERS]
    + ["d_thumb_index", "d_thumb_middle", "d_index_middle", "d_thumb_pinky", "d_thumb_ringmcp",
       "a_thumb_index", "spread_index_middle"]
)  # fmt: skip


def shape_features(canon: np.ndarray) -> np.ndarray:
    """(N, 21, 2) canonical landmarks -> (N, F) features.

    - 42 canonical coordinates (the full shape);
    - per finger: straightness (tip-to-base distance over the path length: 1 = straight),
      reach (tip distance from the wrist), and the cosines of its two joints;
    - a few distances that tell the look-alikes apart: thumb-index tips (7, 8, OK sign),
      thumb-pinky tips (6), index-middle spread (2 vs crossed fingers), and the angle between
      the thumb and the index (the L of 8).
    """
    p = canon.astype(np.float64)
    n = len(p)
    out = [p.reshape(n, -1)]
    straight, reach, bend1, bend2 = [], [], [], []
    for joints in FINGERS.values():
        a, b, c, d = (p[:, j] for j in joints)
        path = (np.linalg.norm(b - a, axis=-1) + np.linalg.norm(c - b, axis=-1)
                + np.linalg.norm(d - c, axis=-1))  # fmt: skip
        straight.append(np.linalg.norm(d - a, axis=-1) / (path + EPS))
        reach.append(np.linalg.norm(d, axis=-1))
        bend1.append(_angle(a, b, c))
        bend2.append(_angle(b, c, d))
    out += [np.stack(straight, 1), np.stack(reach, 1), np.stack(bend1, 1), np.stack(bend2, 1)]
    t, i, m, pk = p[:, THUMB[3]], p[:, INDEX[3]], p[:, MIDDLE[3]], p[:, PINKY[3]]
    thumb_dir = p[:, THUMB[3]] - p[:, THUMB[1]]
    index_dir = p[:, INDEX[3]] - p[:, INDEX[0]]
    cos_ti = (thumb_dir * index_dir).sum(-1) / (
        np.linalg.norm(thumb_dir, axis=-1) * np.linalg.norm(index_dir, axis=-1) + EPS
    )
    extra = np.stack([
        np.linalg.norm(t - i, axis=-1),
        np.linalg.norm(t - m, axis=-1),
        np.linalg.norm(i - m, axis=-1),
        np.linalg.norm(t - pk, axis=-1),
        np.linalg.norm(t - p[:, RING[0]], axis=-1),
        cos_ti,
        np.linalg.norm(p[:, INDEX[2]] - p[:, MIDDLE[2]], axis=-1),
    ], 1)  # fmt: skip
    out.append(extra)
    return np.concatenate(out, axis=1).astype(np.float32)


def featurize(lm: np.ndarray) -> np.ndarray:
    """Image landmarks (N, 21, 2) -> model features (N, F)."""
    return shape_features(canonicalize(lm))


N_FEATURES = len(FEATURE_NAMES)
