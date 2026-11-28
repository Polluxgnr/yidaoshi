"""Synthesising the two numbers HaGRID lacks (7 and 9) by editing real hands.

Idea (decision 0004). Instead of drawing hands from scratch, take a *real* hand from HaGRID
whose palm, folded fingers and camera angle are already realistic, and re-pose only the fingers
that define the number, with simple 3D finger kinematics:

  * 9 = index finger hooked: knuckle nearly straight, middle joint bent 70-110 deg, last joint
    30-70 deg. Bases: real "one" hands (index up) and real fists.
  * 7 = thumb, index and middle fingertips pinched together, ring and little fingers folded.
    Base: real fists, which already have the two folded fingers.

How it works, on canonical landmarks (wrist at 0, palm axis up, unit palm size):
  1. lift the real hand to 3D with z = 0 (the palm is roughly planar);
  2. rebuild the chosen fingers joint by joint: each phalanx keeps a *real* person's length
     (borrowed from a random real open hand), points along that person's finger direction,
     and is rotated out of the image plane by the joint's flexion;
  3. tilt the whole hand by a random pitch / yaw / roll and project back to 2D, so that the
     edited fingers are foreshortened consistently with the rest of the hand;
  4. add landmark jitter of the size MediaPipe produces.

Trusting this needs evidence, so the same recipes also rebuild numbers that *do* exist in
HaGRID (1, 2, 6, 8) from fists. Training without their real examples and testing on the real
ones measures how well a model trained on edited hands transfers to real hands
(``scripts/run_synth_validation.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import INDEX, MIDDLE, PINKY, RING, THUMB

FINGER_JOINTS = {"thumb": THUMB, "index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}
ORDER = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class BoneBank:
    """Real hand proportions, measured on open hands (one row per real hand).

    lengths[h, f, k]: length of segment k of finger f (thumb: CMC->MCP->IP->tip).
    angles[h, f]: in-plane direction of the straight finger, radians clockwise from +y.
    """

    lengths: np.ndarray  # (H, 5, 3)
    angles: np.ndarray  # (H, 5)

    @classmethod
    def from_open_hands(cls, canon: np.ndarray, max_rows: int = 20000, seed: int = 0) -> BoneBank:
        rng = np.random.default_rng(seed)
        if len(canon) > max_rows:
            canon = canon[rng.choice(len(canon), max_rows, replace=False)]
        lengths, angles = [], []
        for name in ORDER:
            j = FINGER_JOINTS[name]
            pts = canon[:, list(j)]
            seg = np.linalg.norm(np.diff(pts, axis=1), axis=-1)  # (H, 3)
            lengths.append(seg)
            d = pts[:, 3] - pts[:, 0]
            angles.append(np.arctan2(d[:, 0], d[:, 1]))
        lengths, angles = np.stack(lengths, 1), np.stack(angles, 1)
        # keep hands whose fingers look straight and plausible (drop MediaPipe failures)
        ok = np.all(np.isfinite(lengths), axis=(1, 2)) & np.all(lengths > 0.05, axis=(1, 2))
        ok &= np.all(lengths < 1.2, axis=(1, 2))
        return cls(lengths[ok].astype(np.float32), angles[ok].astype(np.float32))

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        i = rng.integers(0, len(self.lengths), n)
        return self.lengths[i], self.angles[i]


def _chain(base: np.ndarray, angle: np.ndarray, lengths: np.ndarray, flex: np.ndarray,
           side: np.ndarray) -> np.ndarray:  # fmt: skip
    """3 joints after ``base`` for a finger with cumulative flexion out of the palm plane.

    base (N, 3), angle (N,), lengths (N, 3), flex (N, 3) radians, side (N,) = +1 or -1 (which
    way is "towards the palm" relative to the camera; unknown from 2D, so random).
    """
    u = np.stack([np.sin(angle), np.cos(angle), np.zeros_like(angle)], 1)  # in-plane direction
    z = np.stack([np.zeros_like(angle), np.zeros_like(angle), side], 1)
    out, p, phi = [], base, np.zeros(len(base))
    for k in range(3):
        phi = phi + flex[:, k]
        d = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * z
        p = p + lengths[:, k : k + 1] * d
        out.append(p)
    return np.stack(out, 1)  # (N, 3, 3)


MAX_PITCH_DEG = 45.0
MAX_YAW_DEG = 85.0  # almost the whole visible hemisphere: people show 7 and 9 side-on


def _rotate_project(p3: np.ndarray, rng: np.random.Generator, max_pitch: float,
                    max_yaw: float | None = None) -> np.ndarray:  # fmt: skip
    """Random pitch (about x), yaw (about y, turning the hand side-on) and small roll, then an
    orthographic projection. Angles in radians."""
    n = len(p3)
    max_yaw = max_pitch if max_yaw is None else max_yaw
    pitch = rng.uniform(-max_pitch, max_pitch, n)
    yaw = rng.uniform(-max_yaw, max_yaw, n)
    roll = rng.uniform(-0.2, 0.2, n)
    zeros, ones = np.zeros(n), np.ones(n)
    cx, sx, cy, sy, cz, sz = (np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw),
                              np.cos(roll), np.sin(roll))  # fmt: skip
    rx = np.stack([np.stack([ones, zeros, zeros], -1), np.stack([zeros, cx, -sx], -1),
                   np.stack([zeros, sx, cx], -1)], 1)  # fmt: skip
    ry = np.stack([np.stack([cy, zeros, sy], -1), np.stack([zeros, ones, zeros], -1),
                   np.stack([-sy, zeros, cy], -1)], 1)  # fmt: skip
    rz = np.stack([np.stack([cz, -sz, zeros], -1), np.stack([sz, cz, zeros], -1),
                   np.stack([zeros, zeros, ones], -1)], 1)  # fmt: skip
    rot = rz @ ry @ rx  # (n, 3, 3)
    return np.einsum("nij,nkj->nki", rot, p3)[..., :2].astype(np.float32)


def _u(rng, lo, hi, n):
    return np.radians(rng.uniform(lo, hi, n))


# finger states: (knuckle, middle joint, last joint) flexion ranges in degrees
SPREAD = np.radians(4)  # finger direction noise around its real direction
EXTENDED = ((0, 15), (0, 12), (0, 10))
HOOKED = ((0, 30), (70, 110), (30, 70))
PINCH = ((35, 60), (20, 45), (5, 25))
THUMB_OUT = ((0, 10), (0, 15), (0, 15))


def synthesize(base_canon: np.ndarray, recipe: str, bank: BoneBank, rng: np.random.Generator,
               jitter: float = 0.02) -> np.ndarray:  # fmt: skip
    """Edit real canonical hands into ``recipe`` and return image-like 2D landmarks.

    recipes: "9" (hook index), "7" (pinch thumb+index+middle), and the validation recipes
    "1" (index out), "2" (index+middle out), "6" (thumb+little finger out), "8" (thumb+index L).
    The output is in a canonical-like frame (y up); ``features.canonicalize`` expects image
    coordinates (y down), so y is flipped back before returning.
    """
    n = len(base_canon)
    p = np.concatenate([base_canon.astype(np.float64), np.zeros((n, 21, 1))], axis=2)
    lengths, angles = bank.sample(n, rng)
    lengths, angles = lengths.astype(np.float64), angles.astype(np.float64)
    side = rng.choice([-1.0, 1.0], n)

    def pose(name, ranges, spread=SPREAD):
        j = FINGER_JOINTS[name]
        f = ORDER.index(name)
        flex = np.stack([_u(rng, lo, hi, n) for lo, hi in ranges], 1)
        ang = angles[:, f] + rng.normal(0, spread, n)
        p[:, j[1] : j[3] + 1] = _chain(p[:, j[0]], ang, lengths[:, f], flex, side)

    if recipe == "9":
        pose("index", HOOKED)
    elif recipe == "7":
        pose("index", PINCH)
        pose("middle", PINCH)
        tip_i, tip_m = p[:, INDEX[3]].copy(), p[:, MIDDLE[3]].copy()
        meet = 0.5 * (tip_i + tip_m)
        # fingertips touch: pull both tips (and half-way their last joints) onto the meeting point
        for j, tip in ((INDEX, tip_i), (MIDDLE, tip_m)):
            target = meet + 0.15 * (tip - meet)
            shift = target - tip
            p[:, j[3]] = target
            p[:, j[2]] += 0.5 * shift
        # the thumb tip joins them, its middle joint half-way with a slight outward bow
        t = THUMB
        tip = meet + np.array([0.06, -0.03, 0.0]) + rng.normal(0, 0.02, (n, 3))
        mcp = p[:, t[1]]
        bow = np.stack([np.full(n, 0.08), np.zeros(n), np.zeros(n)], 1)
        p[:, t[2]] = mcp + 0.55 * (tip - mcp) + bow
        p[:, t[3]] = tip
    elif recipe == "1":
        pose("index", EXTENDED)
    elif recipe == "2":
        pose("index", EXTENDED)
        pose("middle", EXTENDED)
    elif recipe == "6":
        pose("thumb", THUMB_OUT, spread=np.radians(8))
        pose("pinky", EXTENDED)
    elif recipe == "8":
        pose("index", EXTENDED)
        # the L: thumb about 70-100 deg away from the index, on the thumb side
        j = THUMB
        flex = np.stack([_u(rng, lo, hi, n) for lo, hi in THUMB_OUT], 1)
        ang = angles[:, 1] + _u(rng, 70, 100, n)
        p[:, j[1] : j[3] + 1] = _chain(p[:, j[0]], ang, lengths[:, 0], flex, side)
    else:
        raise ValueError(f"unknown recipe {recipe!r}")

    out = _rotate_project(p, rng, np.radians(MAX_PITCH_DEG), np.radians(MAX_YAW_DEG))
    out += rng.normal(0, jitter, out.shape).astype(np.float32)
    out[..., 1] *= -1.0  # back to image convention (y down)
    return out


# Which real hands each recipe starts from (HaGRID gesture names)
BASES = {"9": ("one", "fist"), "7": ("fist",), "1": ("fist",), "2": ("fist",), "6": ("fist",),
         "8": ("fist",)}  # fmt: skip
