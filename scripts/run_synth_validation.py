"""Can a model trained on *edited* hands recognise *real* ones? (decision 0004)

For each number that HaGRID does contain (1, 2, 6, 8) we pretend it does not:
  * oracle: train on all real numbers (+ synthetic 7, 9 as in the final model);
  * synthetic: remove that number's real hands from training and replace them with hands
    edited by the same recipes that make 7 and 9 (from real fists).
Both are scored on the *real* hands of that number in the val split (unseen people).

If the synthetic model recovers most of the oracle's recall, the editing recipes produce hands
a model can learn from, which is the evidence behind trusting the synthetic 7 and 9.

A second check: can a classifier tell real from synthetic hands of the same number? An AUC near
0.5 means the edited hands are hard to tell apart from real ones; near 1.0 means they are not.

Writes docs/results/synth_validation.json.
"""

from __future__ import annotations

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from yidaoshi.config import CLASSES, RESULTS, SEED
from yidaoshi.data import load
from yidaoshi.datasets import (
    PER_NONE_GESTURE,
    PER_NUMBER,
    SYNTH_PER_NUMBER,
    bone_bank,
    build_split,  # fmt: skip
    concat,
    synthetic,
    tilt_jitter,
)
from yidaoshi.features import featurize
from yidaoshi.metrics import bootstrap_by_person
from yidaoshi.models import MLPClassifier

NUMBERS = (1, 2, 6, 8)


def recall_of(k):
    return lambda y, p: float((p[y == k] == k).mean())


def precision_of(k):
    return lambda y, p: float((y[p == k] == k).mean()) if (p == k).any() else 0.0


def fit(train, epochs):
    def epoch_data(ep):
        return featurize(tilt_jitter(train.lm, np.random.default_rng(SEED + ep))), train.y

    X0, _ = epoch_data(10_000)  # a separate augmentation draw for the scaler statistics
    X0 = X0[:, :42]  # the shipped model reads the 42 canonical coordinates
    return MLPClassifier(epochs=epochs).fit(
        X0, train.y, epoch_data=lambda ep: (epoch_data(ep)[0][:, :42], train.y), log=lambda m: None
    )


def main(epochs: int = 15) -> None:
    t0 = time.time()
    train_df = load("train")
    bank = bone_bank(train_df)
    val = build_split("val", bank=bank, seed=SEED + 100)
    val_real = val.subset(val.source == "real")
    X_val = featurize(val_real.lm)
    full = build_split("train", per_number=PER_NUMBER, per_none=PER_NONE_GESTURE,
                       synth_n=SYNTH_PER_NUMBER, bank=bank)  # fmt: skip
    oracle = fit(full, epochs)
    p_oracle = oracle.predict(X_val)
    print(f"oracle trained ({time.time() - t0:.0f}s)", flush=True)

    rows = {}
    for k in NUMBERS:
        no_k = full.subset(~((full.y == k) & (full.source == "real")))
        synth_k = synthetic(train_df, str(k), SYNTH_PER_NUMBER, bank, SEED + 1000 + k)
        model = fit(concat(no_k, synth_k), epochs)
        p = model.predict(X_val)
        y = val_real.y
        r_o = bootstrap_by_person(y, p_oracle, val_real.user, recall_of(k), n=300)
        r_s = bootstrap_by_person(y, p, val_real.user, recall_of(k), n=300)
        prec = bootstrap_by_person(y, p, val_real.user, precision_of(k), n=300)
        wrong = p[(y == k) & (p != k)]
        top_conf = {CLASSES[c]: int((wrong == c).sum()) for c in np.unique(wrong)}
        # real vs synthetic discriminability on the same number
        real_k = featurize(full.lm[(full.y == k) & (full.source == "real")][:8000])
        syn_k = featurize(synth_k.lm[:8000])
        Xd = np.concatenate([real_k, syn_k])
        yd = np.r_[np.zeros(len(real_k)), np.ones(len(syn_k))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        auc = roc_auc_score(yd, cross_val_predict(clf, Xd, yd, cv=3, method="predict_proba")[:, 1])
        rows[str(k)] = {"oracle_recall": r_o, "synthetic_recall": r_s, "synthetic_precision": prec,
                        "misread_as": top_conf, "real_vs_synth_auc": float(auc)}  # fmt: skip
        print(f"{k}: recall real-trained {r_o[0]:.3f}  synthetic-trained {r_s[0]:.3f} "
              f"[{r_s[1]:.3f}, {r_s[2]:.3f}]  precision {prec[0]:.3f}  real-vs-synth AUC {auc:.3f}  "
              f"misread as {top_conf} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "synth_validation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
