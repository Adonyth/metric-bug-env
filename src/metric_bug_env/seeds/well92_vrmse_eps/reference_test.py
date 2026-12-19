import numpy as np

from metric import vrmse


def test_vrmse_honours_caller_eps_on_constant_target():
    # Zero-variance target: the denominator is eps alone, so vrmse == sqrt(mse / eps).
    y = np.full((64, 1), 3.0)
    x = y + 1.0
    assert np.allclose(vrmse(x, y, 1, eps=10.0), np.sqrt(1.0 / 10.0))


def test_vrmse_eps_changes_result():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2, 16, 16, 3))
    x = y + rng.normal(scale=0.1, size=y.shape)
    assert not np.allclose(vrmse(x, y, 2, eps=1.0), vrmse(x, y, 2, eps=1e-7))


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_vrmse_matches_spec_formula():
    rng = np.random.default_rng(7)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(loc=1.0, scale=2.0, size=shape)
        x = y + rng.normal(scale=0.7, size=shape)
        d, t = _spatial(x - y, n), _spatial(y, n)
        mse = np.mean(d * d, axis=-1)
        var = np.var(t, axis=-1, ddof=1)
        for eps, kwargs in [(1e-7, {}), (0.3, {"eps": 0.3})]:
            expected = np.sqrt(mse / (var + eps))
            assert np.allclose(vrmse(x, y, n, **kwargs), expected, rtol=1e-6)


def test_vrmse_default_eps_on_constant_target():
    y = np.full((10, 1), 2.0)
    x = y + 1.0
    assert np.allclose(vrmse(x, y, 1), np.sqrt(1.0 / 1e-7), rtol=1e-6)
