import json
import shutil
import subprocess

import numpy as np
import pytest

from yidaoshi.config import WEB
from yidaoshi.stabilizer import Stabilizer


def onehot(k, n=11, p=0.9):
    v = np.full(n, (1 - p) / (n - 1))
    v[k] = p
    return v


def run(stab, seq, dt=33.0):
    return [
        stab.update(None if k is None else onehot(k), i * dt)["committed"]
        for i, k in enumerate(seq)
    ]


def test_needs_400ms_of_the_same_number():
    out = run(Stabilizer(), [3] * 20)
    first = out.index(3)
    assert 10 <= first <= 16  # ~400 ms plus the smoothing lag at 30 fps


def test_brief_flicker_never_shows():
    seq = [2] * 30 + [7] * 3 + [2] * 10  # a 100 ms glitch towards 7
    assert 7 not in run(Stabilizer(), seq)


def test_losing_the_hand_resets():
    assert run(Stabilizer(), [5] * 30 + [None])[-1] == 0


def test_frame_rate_independent():
    slow = run(Stabilizer(), [4] * 12, dt=66.0)  # 15 fps
    fast = run(Stabilizer(), [4] * 48, dt=16.5)  # 60 fps
    t_slow = slow.index(4) * 66.0
    t_fast = fast.index(4) * 16.5
    assert abs(t_slow - t_fast) < 80


RUNNER = """
import { Stabilizer } from "./stabilizer.js";
const seq = JSON.parse(process.argv[2]);
const s = new Stabilizer();
console.log(JSON.stringify(seq.map(([p, t]) => s.update(p, t).committed)));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_twin_agrees():
    ks = [2] * 25 + [6] * 4 + [8] * 30 + [None] + [10] * 20
    seq = [[None if k is None else onehot(k).tolist(), i * 33.0] for i, k in enumerate(ks)]
    runner = WEB / "_stab_runner.mjs"
    runner.write_text(RUNNER)
    try:
        res = subprocess.run([shutil.which("node"), runner.name, json.dumps(seq)], cwd=WEB,
                             capture_output=True, text=True, timeout=60)  # fmt: skip
    finally:
        runner.unlink(missing_ok=True)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == run(Stabilizer(), ks)
