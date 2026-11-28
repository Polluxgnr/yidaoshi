"""Compare candidate models on the validation people (HaGRID val split, person-disjoint).

Writes docs/results/models_val.json and saves every fitted model under experiments/runs/models/.
The test split is not touched here: it is used once, by scripts/evaluate_test.py, on the model
chosen from this table (decision 0005).
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np

from yidaoshi.config import CLASSES, RESULTS, RUNS, SEED
from yidaoshi.data import load
from yidaoshi.datasets import (
    PER_NONE_GESTURE,
    PER_NUMBER,
    SYNTH_PER_NUMBER,
    bone_bank,
    build_split,
    tilt_jitter,
)
from yidaoshi.features import featurize
from yidaoshi.metrics import accuracy, bootstrap_by_person, macro_f1, per_class_recall
from yidaoshi.models import FingerCountRule, MLPClassifier, boosted_trees, logistic

N_COORDS = 42  # the first 42 features are the canonical coordinates


def main() -> None:
    t0 = time.time()
    bank = bone_bank(load("train"))
    train = build_split("train", per_number=PER_NUMBER, per_none=PER_NONE_GESTURE,
                        synth_n=SYNTH_PER_NUMBER, bank=bank)  # fmt: skip
    val = build_split("val", bank=bank, seed=SEED + 100)
    print(f"train {len(train)} hands, val {len(val)} hands ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    X_aug = featurize(tilt_jitter(train.lm, rng))  # one augmented copy for the sklearn models
    X_val = featurize(val.lm)
    y, y_val = train.y, val.y

    def epoch_data(ep):
        r = np.random.default_rng(SEED + ep)
        return featurize(tilt_jitter(train.lm, r)), y

    models = {
        "finger-count rule": (FingerCountRule(), slice(None)),
        "logistic regression": (logistic(), slice(None)),
        "boosted trees": (boosted_trees(), slice(None)),
        "MLP, coordinates only": (MLPClassifier(), slice(0, N_COORDS)),
        "MLP, coordinates + shape features": (MLPClassifier(), slice(None)),
    }
    out_dir = RUNS / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (model, cols) in models.items():
        t = time.time()
        if isinstance(model, MLPClassifier):
            model.fit(X_aug[:, cols], y, X_val[:, cols], y_val,
                      epoch_data=lambda ep, c=cols: (epoch_data(ep)[0][:, c], y))  # fmt: skip
        else:
            model.fit(X_aug[:, cols], y)
        pred = model.predict(X_val[:, cols])
        acc = bootstrap_by_person(y_val, pred, val.user, accuracy, n=300)
        f1 = bootstrap_by_person(y_val, pred, val.user, macro_f1, n=300)
        res = {
            "accuracy": acc, "macro_f1": f1, "recall": per_class_recall(y_val, pred),
            "real_accuracy": accuracy(y_val[val.source == "real"], pred[val.source == "real"]),
            "fit_seconds": round(time.time() - t, 1),
            "params": getattr(model, "n_params", None),
        }  # fmt: skip
        results[name] = res
        with open(
            out_dir / f"{name.replace(' ', '_').replace(',', '').replace('+', 'plus')}.pkl", "wb"
        ) as f:
            pickle.dump(model, f)
        rec = " ".join(f"{k}:{v:.2f}" for k, v in res["recall"].items())
        print(f"{name:36s} acc {acc[0]:.4f} [{acc[1]:.4f}, {acc[2]:.4f}]  macro-F1 {f1[0]:.4f}  "
              f"({res['fit_seconds']}s)\n    recall {rec}", flush=True)  # fmt: skip

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "models_val.json").write_text(json.dumps({"classes": CLASSES, "results": results,
                                                         "n_train": len(train), "n_val": len(val)},
                                                        indent=2))  # fmt: skip


if __name__ == "__main__":
    main()
