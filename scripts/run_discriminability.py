"""How easy is it to tell an edited hand from a real one of the same number?

Both sides go through the same random viewpoint + jitter as in training (the real hands through
the training augmentation, the edited ones through the synthesis), so the classifier can only use
differences in hand *shape*. 3-fold cross-validated AUC of a logistic regression:
0.5 = indistinguishable, 1.0 = trivially separable. Updates docs/results/synth_validation.json.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from yidaoshi.config import RESULTS, SEED
from yidaoshi.data import landmarks, load
from yidaoshi.datasets import bone_bank, synthetic, tilt_jitter
from yidaoshi.features import featurize


def main(n: int = 8000) -> None:
    df = load("train")
    bank = bone_bank(df)
    path = RESULTS / "synth_validation.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    rng = np.random.default_rng(SEED)
    for k in (1, 2, 6, 8):
        real = df[df.number == k].sample(n, random_state=SEED)
        Xr = featurize(tilt_jitter(landmarks(real), rng))
        Xs = featurize(synthetic(df, str(k), n, bank, SEED + 2000 + k).lm)
        X, y = np.concatenate([Xr, Xs]), np.r_[np.zeros(n), np.ones(n)]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        auc = roc_auc_score(y, cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1])
        res.setdefault(str(k), {})["real_vs_synth_auc"] = float(auc)
        print(f"number {k}: real vs edited AUC {auc:.3f}")
    path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
