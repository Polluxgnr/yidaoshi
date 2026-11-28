"""Fast development loop for the synthesis recipes (logistic regression, ~1 minute).

Prints val accuracy (unseen people, real + synthetic) and the predictions on the Wikipedia photos.
Those photos steered the design of the recipes (see decision 0004), so they are a development
set: any score on them is optimistic.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from yidaoshi.config import CLASSES, DATA, SEED
from yidaoshi.data import load
from yidaoshi.datasets import PER_NONE_GESTURE, bone_bank, build_split, tilt_jitter
from yidaoshi.features import featurize
from yidaoshi.models import logistic


def main(per_number: int = 8000) -> None:
    bank = bone_bank(load("train"))
    train = build_split("train", per_number=per_number, per_none=PER_NONE_GESTURE // 2,
                        synth_n=per_number, bank=bank)  # fmt: skip
    val = build_split("val", bank=bank, seed=SEED + 100)
    X = featurize(tilt_jitter(train.lm, np.random.default_rng(SEED)))
    m = logistic().fit(X, train.y)
    pv = m.predict(featurize(val.lm))
    real = val.source == "real"
    print(
        f"val acc all {np.mean(pv == val.y):.4f}  real {np.mean(pv[real] == val.y[real]):.4f}  "
        f"synth 7 {np.mean(pv[val.y == 7] == 7):.3f}  synth 9 {np.mean(pv[val.y == 9] == 9):.3f}"
    )
    d = json.loads((DATA / "external/wiki/landmarks.json").read_text())
    P = m.predict_proba(featurize(np.array([v["landmarks"] for v in d.values()])))
    ok = 0
    for (f, v), p in zip(d.items(), P):
        top = np.argsort(-p)[:2]
        ok += CLASSES[top[0]] == str(v["number"])
        print(
            f"  {v['number']:>2} -> {CLASSES[top[0]]:>4} ({p[top[0]]:.2f}), "
            f"2nd {CLASSES[top[1]]} ({p[top[1]]:.2f})  {f}"
        )
    print(f"wiki {ok}/{len(d)}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
