import numpy as np

from metric import pearson_r


def test_correlation_is_centred_per_field():
    t = np.linspace(0.0, 1.0, 50)
    # Two fields, both perfectly anti-correlated, the second offset by 100.
    y = np.stack([t, t + 100.0], axis=-1)
    x = np.stack([-t, -t + 100.0], axis=-1)
    assert np.allclose(pearson_r(x, y, 1), [-1.0, -1.0], atol=1e-6)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_pearson_matches_spec_formula():
    rng = np.random.default_rng(10)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(size=shape) + np.arange(shape[-1]) * 5.0
        x = 0.5 * y + rng.normal(size=shape) - 3.0
        xs, ys = _spatial(x, n), _spatial(y, n)
        xc = xs - xs.mean(axis=-1, keepdims=True)
        yc = ys - ys.mean(axis=-1, keepdims=True)
        sx = np.sqrt(np.mean(xc * xc, axis=-1))
        sy = np.sqrt(np.mean(yc * yc, axis=-1))
        for eps, kwargs in [(1e-7, {}), (0.5, {"eps": 0.5})]:
            expected = np.mean(xc * yc, axis=-1) / (sx * sy + eps)
            assert np.allclose(pearson_r(x, y, n, **kwargs), expected, rtol=1e-6)


def test_default_eps_matters_for_tiny_signals():
    t = np.linspace(-1.0, 1.0, 40)[:, None] * 1e-4  # variance ~3e-9, comparable to eps
    v = np.mean((t - t.mean()) ** 2)
    assert np.allclose(pearson_r(t, t, 1), v / (v + 1e-7), rtol=1e-6)
