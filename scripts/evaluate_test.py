"""Final evaluation of the chosen model on the test people (opened once, decision 0005).

1. Temperature scaling fitted on validation people (never on test).
2. Test accuracy / macro-F1 with person-level bootstrap intervals; real numbers and the
   synthetic 7 and 9 reported separately, because the latter are only as good as the generator.
3. Slices: gender, ethnicity, age (HaGRID's automatic annotations), hand orientation in the image,
   hand size in the image (a proxy for distance to the camera).
4. The 13 Wikipedia photos (a development set, see decision 0004).
5. Export to web/model.json with the fitted temperature and the guide icons.

Usage: python scripts/evaluate_test.py experiments/runs/models/<model>.pkl
"""

from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from yidaoshi.config import CLASSES, DATA, RESULTS, SEED, WEB
from yidaoshi.data import load
from yidaoshi.datasets import bone_bank, build_split
from yidaoshi.export import class_icons, mlp_to_spec, write
from yidaoshi.features import canonicalize, featurize
from yidaoshi.metrics import (
    accuracy,
    bootstrap_by_person,
    confusion,
    ece,
    macro_f1,
    per_class_recall,  # fmt: skip
)


def nll(logits, y, t):
    z = logits / t
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -logp[np.arange(len(y)), y].mean()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def slice_acc(y, p, people, mask):
    if mask.sum() < 200:
        return None
    est, lo, hi = bootstrap_by_person(y[mask], p[mask], people[mask], accuracy, n=300)
    return {"n_hands": int(mask.sum()), "n_people": int(len(np.unique(people[mask]))),
            "accuracy": [est, lo, hi]}  # fmt: skip


def main(model_path: str) -> None:
    model = pickle.load(open(model_path, "rb"))
    bank = bone_bank(load("train"))
    val = build_split("val", bank=bank, seed=SEED + 100)
    test = build_split("test", bank=bank, seed=SEED + 200)
    Xv, Xt = featurize(val.lm), featurize(test.lm)

    # 1. calibration on validation people
    zv = model.logits(Xv)
    t = minimize_scalar(lambda t: nll(zv, val.y, t), bounds=(0.3, 5.0), method="bounded").x
    zt = model.logits(Xt)
    pt_raw, pt = softmax(zt), softmax(zt / t)
    calib = {"temperature": float(t), "ece_val_before": ece(softmax(zv), val.y),
             "ece_val_after": ece(softmax(zv / t), val.y), "ece_test_before": ece(pt_raw, test.y),
             "ece_test_after": ece(pt, test.y)}  # fmt: skip
    print(
        f"temperature {t:.3f}  ECE test {calib['ece_test_before']:.4f} -> {calib['ece_test_after']:.4f}"
    )

    # 2. headline numbers
    pred = pt.argmax(1)
    y, people = test.y, test.user
    real = test.source == "real"
    res = {
        "n_hands": len(y), "n_people": int(len(np.unique(people[real]))),
        "accuracy_all": bootstrap_by_person(y, pred, people, accuracy),
        "macro_f1_all": bootstrap_by_person(y, pred, people, macro_f1),
        "accuracy_real": bootstrap_by_person(y[real], pred[real], people[real], accuracy),
        "macro_f1_real": bootstrap_by_person(y[real], pred[real], people[real], macro_f1),
        "recall": per_class_recall(y, pred),
        "confusion": confusion(y, pred).tolist(),
        "calibration": calib,
    }  # fmt: skip
    print(
        f"test accuracy (all) {res['accuracy_all'][0]:.4f} "
        f"[{res['accuracy_all'][1]:.4f}, {res['accuracy_all'][2]:.4f}]  real only "
        f"{res['accuracy_real'][0]:.4f} [{res['accuracy_real'][1]:.4f}, {res['accuracy_real'][2]:.4f}]"
    )
    print("recall", {k: round(v, 3) for k, v in res["recall"].items()})

    # 3. slices (real hands only: the metadata belongs to real people)
    yr, pr, ur = y[real], pred[real], people[real]
    meta = test.meta.iloc[np.flatnonzero(real)].reset_index(drop=True)
    slices = {"gender": {}, "race": {}, "age": {}, "orientation": {}, "hand_size": {}}
    for g in ["female", "male"]:
        slices["gender"][g] = slice_acc(yr, pr, ur, (meta.gender == g).to_numpy())
    for r in meta.race.dropna().unique():
        slices["race"][r] = slice_acc(yr, pr, ur, (meta.race == r).to_numpy())
    age = meta.age.astype(float).to_numpy()
    for lo, hi in [(18, 25), (25, 35), (35, 45), (45, 55), (55, 100)]:
        slices["age"][f"{lo}-{hi}"] = slice_acc(yr, pr, ur, (age >= lo) & (age < hi))
    lm = test.lm[real]
    axis = lm[:, 9] - lm[:, 0]
    angle = np.degrees(np.arctan2(axis[:, 0], -axis[:, 1]))  # 0 = fingers up, +90 = pointing right
    for lo, hi in [(-180, -135), (-135, -45), (-45, 45), (45, 135), (135, 181)]:
        slices["orientation"][f"{lo} to {hi} deg"] = slice_acc(
            yr, pr, ur, (angle >= lo) & (angle < hi)
        )
    size = np.linalg.norm(lm[:, [5, 9, 13, 17]] - lm[:, [0]], axis=-1).mean(1)
    qs = np.quantile(size, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for a, b in zip(qs[:-1], qs[1:]):
        slices["hand_size"][f"{a:.3f}-{b:.3f}"] = slice_acc(yr, pr, ur, (size >= a) & (size <= b))
    res["slices"] = slices
    for k, v in slices.items():
        print(k, {s: (round(d["accuracy"][0], 3) if d else None) for s, d in v.items()})

    # 4. the Wikipedia photos (development set)
    wiki = json.loads((DATA / "external/wiki/landmarks.json").read_text())
    sources = json.loads((DATA / "external/wiki/SOURCES.json").read_text(encoding="utf-8"))
    pw = softmax(model.logits(featurize(np.array([v["landmarks"] for v in wiki.values()]))) / t)
    res["wiki"] = [{"file": f, "number": v["number"], "predicted": CLASSES[int(p.argmax())],
                    "p_true": float(p[v["number"]]), "licence": sources[f]["licence"],
                    "author": sources[f]["author"], "page": sources[f]["page"]}
                   for (f, v), p in zip(wiki.items(), pw)]  # fmt: skip
    print(
        "wiki", sum(r["predicted"] == str(r["number"]) for r in res["wiki"]), "/", len(res["wiki"])
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "test.json").write_text(json.dumps(res, indent=2, default=float))

    # 5. export for the browser
    canon = canonicalize(val.lm)
    spec = mlp_to_spec(model, t, class_icons(canon, val.y))
    write(spec, WEB / "model.json")
    np.savez(
        RESULTS / "test_predictions.npz",
        y=y,
        p=pt,
        source=test.source.astype("U5"),
        user=people.astype("U80"),
    )  # fixed-width text: loadable without pickle
    print("exported", WEB / "model.json", f"({model.n_params} weights)")


if __name__ == "__main__":
    main(sys.argv[1])
