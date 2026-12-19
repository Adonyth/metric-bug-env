import numpy as np

from metric import nmse


def test_eps_is_added_not_used_as_floor():
    y = np.ones((8, 1))  # mean(y**2) = 1
    x = y + 1.0          # mse = 1
    assert np.allclose(nmse(x, y, 1, eps=0.5), 1.0 / 1.5)
    assert np.allclose(nmse(x, y, 1, eps=3.0), 1.0 / 4.0)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_nmse_matches_spec_formula():
    rng = np.random.default_rng(11)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(loc=0.5, size=shape)
        x = y + rng.normal(scale=0.3, size=shape)
        d, t = _spatial(x - y, n), _spatial(y, n)
        for eps, kwargs in [(1e-7, {}), (0.2, {"eps": 0.2})]:
            expected = np.mean(d * d, axis=-1) / (np.mean(t * t, axis=-1) + eps)
            assert np.allclose(nmse(x, y, n, **kwargs), expected, rtol=1e-6)


def test_nmse_default_eps_on_zero_target():
    y = np.zeros((6, 1))
    x = y + 1.0
    assert np.allclose(nmse(x, y, 1), 1.0 / 1e-7, rtol=1e-6)
