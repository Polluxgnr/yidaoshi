"""Export the chosen MLP for the browser: weights, standardisation, temperature, icons.

Plain JSON (no ONNX, no TF.js): the network has a few thousand weights and the JavaScript forward
pass in ``web/model.js`` is 30 lines, so the page loads fast and has no ML dependency.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import CLASSES
from .features import FEATURE_NAMES
from .models import MLPClassifier


def mlp_to_spec(model: MLPClassifier, temperature: float, icons: dict[str, list]) -> dict:
    layers = []
    for m in model.model_.net:
        if hasattr(m, "weight"):
            layers.append({"W": np.round(m.weight.detach().numpy().astype(np.float64), 6).tolist(),
                           "b": np.round(m.bias.detach().numpy().astype(np.float64), 6).tolist()})  # fmt: skip
    return {
        "classes": CLASSES,
        "features": FEATURE_NAMES[: len(model.mean_)],
        "mean": np.round(model.mean_.astype(np.float64), 6).tolist(),
        "std": np.round(model.std_.astype(np.float64), 6).tolist(),
        "layers": layers,
        "temperature": float(temperature),
        "icons": icons,
    }


def class_icons(canon: np.ndarray, y: np.ndarray) -> dict[str, list]:
    """A typical hand per number for the on-page guide: the real hand closest to the class median."""
    icons = {}
    for k in range(1, 11):
        c = canon[y == k]
        if not len(c):
            continue
        med = np.median(c, axis=0)
        best = c[np.argmin(np.abs(c - med).sum(axis=(1, 2)))]
        icons[str(k)] = np.round(best.astype(np.float64), 3).tolist()
    return icons


def write(spec: dict, path: Path) -> None:
    path.write_text(json.dumps(spec, separators=(",", ":")))
