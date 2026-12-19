import numpy as np

from metric import vmse


def test_vmse_honours_caller_eps_on_constant_target():
    # Zero-variance target: vmse == mse / eps.
    y = np.full((64, 1), 3.0)
    x = y + 2.0
    assert np.allclose(vmse(x, y, 1, eps=8.0), 4.0 / 8.0)


def test_vmse_eps_changes_result():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(3, 32, 2))
    x = y + 0.5
    assert not np.allclose(vmse(x, y, 1, eps=2.0), vmse(x, y, 1))


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_vmse_matches_spec_formula():
    rng = np.random.default_rng(8)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(loc=-1.0, scale=1.5, size=shape)
        x = y + rng.normal(scale=0.4, size=shape)
        d, t = _spatial(x - y, n), _spatial(y, n)
        mse = np.mean(d * d, axis=-1)
        var = np.var(t, axis=-1, ddof=1)
        for eps, kwargs in [(1e-7, {}), (0.3, {"eps": 0.3})]:
            assert np.allclose(vmse(x, y, n, **kwargs), mse / (var + eps), rtol=1e-6)


def test_vmse_default_eps_on_constant_target():
    y = np.full((10, 1), 2.0)
    x = y + 1.0
    assert np.allclose(vmse(x, y, 1), 1.0 / 1e-7, rtol=1e-6)
