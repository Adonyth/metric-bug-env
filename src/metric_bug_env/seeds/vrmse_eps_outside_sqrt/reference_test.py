import numpy as np

from metric import vrmse


def test_eps_goes_inside_the_square_root():
    y = np.full((16, 1), 5.0)  # zero variance
    x = y + 2.0                # mse = 4
    assert np.allclose(vrmse(x, y, 1, eps=4.0), 1.0)  # sqrt(4 / 4)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_vrmse_matches_spec_formula():
    rng = np.random.default_rng(12)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(loc=2.0, scale=0.8, size=shape)
        x = y + rng.normal(scale=0.5, size=shape)
        d, t = _spatial(x - y, n), _spatial(y, n)
        mse = np.mean(d * d, axis=-1)
        var = np.var(t, axis=-1, ddof=1)
        for eps, kwargs in [(1e-7, {}), (0.6, {"eps": 0.6})]:
            assert np.allclose(vrmse(x, y, n, **kwargs), np.sqrt(mse / (var + eps)), rtol=1e-6)


def test_vrmse_default_eps_on_constant_target():
    y = np.full((10, 1), 2.0)
    x = y + 1.0
    assert np.allclose(vrmse(x, y, 1), np.sqrt(1.0 / 1e-7), rtol=1e-6)
