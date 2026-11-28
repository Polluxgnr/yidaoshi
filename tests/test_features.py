import numpy as np

from yidaoshi.features import N_FEATURES, canonicalize, featurize


def _hand(seed: int = 0) -> np.ndarray:
    """A plausible right hand in image coordinates (y down), fingers up, palm facing camera."""
    rng = np.random.default_rng(seed)
    pts = np.zeros((21, 2))
    pts[0] = (0, 0)
    knuckles = {5: (0.35, -1.0), 9: (0.1, -1.08), 13: (-0.12, -1.0), 17: (-0.32, -0.88)}
    for base, (x, y) in knuckles.items():
        pts[base] = (x, y)
        for k in range(1, 4):
            pts[base + k] = (x + 0.02 * k, y - 0.35 * k)
    pts[1:5] = [(0.4, -0.25), (0.65, -0.45), (0.85, -0.6), (1.0, -0.75)]
    pts += rng.normal(0, 0.01, pts.shape)
    return (pts * 0.1 + np.array([0.5, 0.6]))[None]


def _transform(lm, angle=0.0, scale=1.0, shift=(0, 0), mirror=False):
    p = lm.copy() - 0.5
    if mirror:
        p[..., 0] *= -1
    c, s = np.cos(angle), np.sin(angle)
    x, y = p[..., 0].copy(), p[..., 1].copy()
    p[..., 0], p[..., 1] = c * x - s * y, s * x + c * y
    return p * scale + 0.5 + np.array(shift)


def test_canonical_frame_is_invariant_to_position_size_rotation_and_side():
    base = canonicalize(_hand())
    for angle, scale, shift, mirror in [(0.7, 0.5, (0.1, -0.2), False), (-2.5, 1.7, (0, 0), True),
                                        (3.1, 0.9, (0.3, 0.1), True)]:  # fmt: skip
        out = canonicalize(_transform(_hand(), angle, scale, shift, mirror))
        np.testing.assert_allclose(out, base, atol=1e-4)


def test_canonical_frame_conventions():
    c = canonicalize(_hand())[0]
    assert np.allclose(c[0], 0)  # wrist at origin
    assert abs(c[9, 0]) < 1e-5 and c[9, 1] > 0  # middle knuckle straight up
    assert c[5, 0] > c[17, 0]  # index knuckle right of the little-finger knuckle
    assert abs(np.linalg.norm(c[[5, 9, 13, 17]], axis=1).mean() - 1) < 1e-5  # unit palm size


def test_features_shape_and_finite():
    f = featurize(np.concatenate([_hand(s) for s in range(5)]))
    assert f.shape == (5, N_FEATURES) and np.isfinite(f).all()
