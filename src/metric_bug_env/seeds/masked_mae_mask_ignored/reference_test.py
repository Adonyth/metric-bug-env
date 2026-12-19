import numpy as np

from metric import masked_mae


def test_finite_fill_values_at_invalid_points_are_ignored():
    y = np.array([[1.0], [1.0], [-9999.0]])
    x = np.array([[2.0], [3.0], [0.0]])
    mask = np.array([[True], [True], [False]])
    assert np.allclose(masked_mae(x, y, mask, 1), 1.5)


def _spatial(a, n):
    """Move the spatial axes to the end and flatten them: shape (..., fields, points)."""
    a = np.moveaxis(a, -1, -1 - n)
    return a.reshape(a.shape[: a.ndim - n] + (-1,))


def test_masked_mae_matches_spec_formula():
    rng = np.random.default_rng(15)
    for n, shape in [(1, (3, 20, 2)), (2, (2, 5, 7, 3))]:
        y = rng.normal(size=shape)
        x = y + rng.normal(scale=1.5, size=shape) - 0.5
        mask = rng.random(size=shape) < 0.6
        d, m = _spatial(x - y, n), _spatial(mask.astype(float), n)
        expected = np.sum(m * np.abs(d), axis=-1) / np.sum(m, axis=-1)
        y_filled = np.where(mask, y, 123.0)
        assert np.allclose(masked_mae(x, y_filled, mask, n), expected, rtol=1e-6)
