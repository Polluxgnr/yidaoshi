"""Figure: real hands vs hands synthesised by the finger-editing recipes."""

from __future__ import annotations

import numpy as np

from yidaoshi.config import ROOT
from yidaoshi.data import landmarks, load
from yidaoshi.features import canonicalize
from yidaoshi.synth import BASES, BoneBank, synthesize
from yidaoshi.viz import draw_hand, new_fig


def main() -> None:
    rng = np.random.default_rng(0)
    df = load("train")
    canon = {g: canonicalize(landmarks(df[df.gesture == g].sample(3000, random_state=0)))
             for g in ["palm", "one", "fist", "peace", "call", "thumb_index"]}  # fmt: skip
    bank = BoneBank.from_open_hands(canon["palm"])
    rows = [("real", "one", "1"), ("synth", "1", "1"), ("real", "peace", "2"), ("synth", "2", "2"),
            ("real", "call", "6"), ("synth", "6", "6"), ("real", "thumb_index", "8"),
            ("synth", "8", "8"), ("synth", "7", "7"), ("synth", "9", "9")]  # fmt: skip
    k = 6
    fig = new_fig(k * 1.3, len(rows) * 1.35)
    for r, (kind, key, number) in enumerate(rows):
        if kind == "real":
            hands = canon[key][:k]
        else:
            base = canon[BASES[key][0]][rng.choice(3000, k)]
            hands = canonicalize(synthesize(base, key, bank, rng))
        for c in range(k):
            ax = fig.add_subplot(len(rows), k, r * k + c + 1)
            draw_hand(ax, hands[c], f"{kind} {number}" if c == 0 else None)
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "synth_examples.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("written", out)


if __name__ == "__main__":
    main()
