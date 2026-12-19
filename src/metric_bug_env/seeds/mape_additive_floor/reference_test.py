import numpy as np

from metric import mape


def test_eps_is_a_floor_not_an_offset():
    y = np.full((4, 1), 2.0)
    x = np.full((4, 1), 3.0)
    # |y| = 2 >= eps = 1, so the floor does not apply: |1| / 2 = 0.5.
    assert np.allclose(mape(x, y, 1, eps=1.0), 0.5)
    # |y| = 2 < eps = 4: the denominator is 4.
    assert np.allclose(mape(x, y, 1, eps=4.0), 0.25)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_mape_matches_spec_formula():
    rng = np.random.default_rng(13)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(scale=2.0, size=shape)
        y[..., 0, :] = 0.0  # some exact zeros, where the floor applies
        x = y + rng.normal(size=shape)
        d, t = _spatial(x - y, n), _spatial(y, n)
        for eps, kwargs in [(1e-8, {}), (0.5, {"eps": 0.5})]:
            expected = np.mean(np.abs(d) / np.maximum(np.abs(t), eps), axis=-1)
            assert np.allclose(mape(x, y, n, **kwargs), expected, rtol=1e-6)
