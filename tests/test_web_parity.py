"""The browser must compute exactly what Python computes: features, then the network's output."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from yidaoshi.config import WEB
from yidaoshi.export import mlp_to_spec
from yidaoshi.features import featurize
from yidaoshi.models import MLPClassifier

NODE = shutil.which("node")

RUNNER = """
import { featurize } from "./features.js";
import { Model } from "./model.js";
const input = JSON.parse(process.argv[2]);
const model = new Model(input.spec);
const out = input.hands.map((lm) => {
  const f = featurize(lm);
  return { features: f, probs: model.probabilities(f) };
});
console.log(JSON.stringify(out));
"""


def _hands(n=6, seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((21, 2))
    base[0] = (300, 400)
    for i, (dx, dy) in enumerate([(40, -40), (70, -70), (90, -100), (110, -120)], 1):
        base[i] = (300 + dx, 400 + dy)
    for f, x in enumerate([330, 300, 270, 245]):
        for k in range(4):
            base[5 + 4 * f + k] = (x, 300 - 45 * k)
    return np.stack([base + rng.normal(0, 15, base.shape) for _ in range(n)]).astype(np.float32)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_javascript_features_and_probabilities_match_python(tmp_path):
    hands = _hands()
    X = featurize(hands)
    rng = np.random.default_rng(1)
    model = MLPClassifier(epochs=1, hidden=(16, 8)).fit(
        np.concatenate([X, X + rng.normal(0, 0.1, X.shape)]).astype(np.float32),
        np.r_[np.arange(6), np.arange(6)] % 11,
        log=lambda m: None,
    )
    spec = mlp_to_spec(model, temperature=1.3, icons={})
    runner = WEB / "_parity_runner.mjs"
    runner.write_text(RUNNER)
    try:
        payload = json.dumps({"spec": spec, "hands": hands.tolist()})
        args_file = tmp_path / "args.json"
        args_file.write_text(payload)
        res = subprocess.run([NODE, runner.name, payload], cwd=WEB, capture_output=True,
                             text=True, timeout=60)  # fmt: skip
        assert res.returncode == 0, res.stderr
        out = json.loads(res.stdout)
    finally:
        runner.unlink(missing_ok=True)
    js_f = np.array([o["features"] for o in out])
    np.testing.assert_allclose(js_f, X, atol=1e-4)
    js_p = np.array([o["probs"] for o in out])
    np.testing.assert_allclose(js_p, model.predict_proba(X, temperature=1.3), atol=1e-4)
