"""Animated README demo: hands of ten different *test* people counting from 1 to 10.

Not a webcam recording: each number is a real test-set hand (7 and 9: hands edited from test-set
fists and "one" hands), and the frames between two numbers interpolate the landmarks, so the
in-between shapes look like a hand changing gesture. Every frame goes through the shipped model
(web/model.json) and the stabiliser, exactly as in the browser.
"""

from __future__ import annotations

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yidaoshi.__main__ import HANZI, WebModel
from yidaoshi.config import ROOT, SEED
from yidaoshi.data import landmarks, load
from yidaoshi.datasets import bone_bank, synthetic
from yidaoshi.features import canonicalize, featurize
from yidaoshi.stabilizer import Stabilizer

W, H = 720, 360
BG, INK, INK2, ACCENT, LINE = (
    (247, 246, 243),
    (20, 20, 19),
    (93, 92, 87),
    (217, 79, 43),
    (228, 226, 220),
)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19),
         (19, 20)]  # fmt: skip
FPS = 15


def font(size):
    for name in ("seguisb.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def cjk_font(size):
    for name in ("msyh.ttc", "simhei.ttf", "NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return font(size)


def pick_hands(rng):
    df = load("test")
    hands = []
    for k in range(1, 11):
        if k in (7, 9):
            h = synthetic(df, str(k), 1, bone_bank(load("train")), SEED + 300 + k).lm[0]
        else:
            row = df[df.number == k].sample(1, random_state=int(rng.integers(1e6)))
            h = landmarks(row)[0]
        hands.append(canonicalize(h[None])[0])
    return hands


def frame(c, state, counted, f_big, f_mid, f_small, f_cjk):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # hand on the left, canonical frame scaled into a 300x300 box
    s, ox, oy = 95, 180, 300
    pts = [(ox + s * x, oy - s * y) for x, y in c]
    for a, b in BONES:
        d.line([pts[a], pts[b]], fill=ACCENT, width=5)
    for p in pts:
        d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(255, 255, 255), outline=INK)
    d.text((24, 18), "hands of 10 test people, replayed", font=f_small, fill=INK2)
    # readout on the right
    n = state["committed"]
    d.rectangle([380, 24, W - 24, H - 24], outline=LINE, width=2)
    d.text((410, 50), str(n) if n else "–", font=f_big, fill=INK)
    if n:
        d.text((560, 62), HANZI[n], font=f_cjk, fill=ACCENT)
    conf = 0.0 if state["smoothed"] is None else float(np.max(state["smoothed"][1:]))
    d.text((410, 200), "confidence", font=f_small, fill=INK2)
    d.rounded_rectangle([410, 222, W - 50, 230], 4, fill=LINE)
    d.rounded_rectangle([410, 222, 410 + (W - 460) * conf, 230], 4, fill=INK2)
    d.text((410, 244), "hold steady", font=f_small, fill=INK2)
    d.rounded_rectangle([410, 266, W - 50, 274], 4, fill=LINE)
    d.rounded_rectangle([410, 266, 410 + (W - 460) * state["progress"], 274], 4, fill=ACCENT)
    d.text((410, 296), f"counted {counted} / 10", font=f_mid, fill=INK)
    return img


def main() -> None:
    rng = np.random.default_rng(SEED)
    model, stab = WebModel(), Stabilizer()
    hands = pick_hands(rng)
    f_big, f_mid, f_small, f_cjk = font(120), font(22), font(16), cjk_font(84)
    frames, t, counted = [], 0.0, 0
    seq = []
    for i, h in enumerate(hands):
        if i:
            prev = hands[i - 1]
            seq += [prev + (h - prev) * a for a in np.linspace(0, 1, 8)[1:-1]]  # transition
        seq += [h + rng.normal(0, 0.01, h.shape) for _ in range(14)]  # hold, with tremor
    for c in seq:
        img_lm = c.copy()
        img_lm[:, 1] *= -1  # back to image convention
        probs = model.probabilities(featurize(img_lm[None]))[0]
        state = stab.update(probs, t)
        if state["committed"] == counted + 1:
            counted += 1
        frames.append(np.asarray(frame(c, state, counted, f_big, f_mid, f_small, f_cjk)))
        t += 1000 / FPS
    frames += [frames[-1]] * FPS
    out = ROOT / "docs" / "media" / "demo.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1 / FPS, loop=0)
    print("written", out, len(frames), "frames, counted", counted)


if __name__ == "__main__":
    main()
