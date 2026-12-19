import numpy as np

from metric import huber


def test_huber_uses_caller_delta():
    y = np.zeros((10, 1))
    x = np.full((10, 1), 2.0)
    # |d| = 2 <= delta = 5: quadratic branch, 0.5 * 4 = 2.
    assert np.allclose(huber(x, y, 1, delta=5.0), 2.0)
    # |d| = 2 > delta = 0.5: linear branch, 0.5 * (2 - 0.25) = 0.875.
    assert np.allclose(huber(x, y, 1, delta=0.5), 0.875)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_huber_matches_spec_formula():
    rng = np.random.default_rng(9)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(size=shape)
        x = y + rng.normal(scale=2.0, size=shape)
        d = _spatial(x - y, n)
        for delta, kwargs in [(1.0, {}), (0.4, {"delta": 0.4}), (2.5, {"delta": 2.5})]:
            a = np.abs(d)
            h = np.where(a <= delta, 0.5 * d * d, delta * (a - 0.5 * delta))
            assert np.allclose(huber(x, y, n, **kwargs), h.mean(axis=-1), rtol=1e-6)
