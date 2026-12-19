import numpy as np

from metric import masked_mse


def test_average_is_over_valid_points_only():
    y = np.zeros((4, 1))
    x = np.array([[2.0], [2.0], [100.0], [100.0]])
    mask = np.array([[True], [True], [False], [False]])
    assert np.allclose(masked_mse(x, y, mask, 1), 4.0)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_masked_mse_matches_spec_formula():
    rng = np.random.default_rng(14)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(size=shape)
        x = y + rng.normal(scale=1.5, size=shape) + 0.25
        mask = rng.random(size=shape) < 0.6
        d, m = _spatial(x - y, n), _spatial(mask.astype(float), n)
        expected = np.sum(m * d * d, axis=-1) / np.sum(m, axis=-1)
        assert np.allclose(masked_mse(x, y, mask, n), expected, rtol=1e-6)
