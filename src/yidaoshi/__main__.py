"""Command line.

    python -m yidaoshi build-data          # HaGRID annotations -> data/processed/*.parquet
    python -m yidaoshi predict photo.jpg   # read the number shown in a photo
    python -m yidaoshi live                # webcam demo in a desktop window (needs .[live])

The browser demo (web/) needs none of this: it reads web/model.json directly.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .config import CLASSES, WEB

HANZI = ["", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]


class WebModel:
    """Runs web/model.json in Python, so desktop and browser use the very same artefact."""

    def __init__(self, path=WEB / "model.json"):
        self.spec = json.loads(path.read_text())
        self.mean, self.std = np.array(self.spec["mean"]), np.array(self.spec["std"])
        self.layers = [(np.array(L["W"]), np.array(L["b"])) for L in self.spec["layers"]]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        from scipy.special import erf

        h = (np.asarray(features, float)[..., : len(self.mean)] - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = 0.5 * h * (1 + erf(h / np.sqrt(2)))
        z = h / self.spec["temperature"]
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)


def cmd_predict(path: str) -> None:
    import cv2

    from .features import featurize
    from .landmarker import detect, make

    lmk, mp = make("image")
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    lm = detect(lmk, mp, rgb)
    if lm is None:
        print("no hand found")
        return
    p = WebModel().probabilities(featurize(lm[None]))[0]
    for k in np.argsort(-p)[:3]:
        print(f"{CLASSES[k]:>5}  {p[k]:.2f}")


def cmd_live(camera: int) -> None:
    import cv2

    from .features import featurize
    from .landmarker import detect, make
    from .stabilizer import Stabilizer

    lmk, mp = make("video")
    model, stab = WebModel(), Stabilizer()
    cap = cv2.VideoCapture(camera)
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        t_ms = int((time.perf_counter() - t0) * 1000)
        lm = detect(lmk, mp, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t_ms)
        probs = None if lm is None else model.probabilities(featurize(lm[None]))[0]
        state = stab.update(probs, t_ms)
        if lm is not None:
            for x, y in lm.astype(int):
                cv2.circle(frame, (int(x), int(y)), 3, (43, 79, 217), -1)
        n = state["committed"]
        label = CLASSES[n] if n else "-"
        cv2.putText(frame, label, (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (255, 255, 255), 8)
        cv2.imshow("yidaoshi (Esc to quit)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(prog="yidaoshi", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    p = sub.add_parser("predict")
    p.add_argument("image")
    live = sub.add_parser("live")
    live.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "build-data":
        from .data import build

        print(build())
    elif args.cmd == "predict":
        cmd_predict(args.image)
    else:
        cmd_live(args.camera)


if __name__ == "__main__":
    main()
