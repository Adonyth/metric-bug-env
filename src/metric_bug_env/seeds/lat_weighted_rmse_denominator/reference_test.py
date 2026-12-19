import numpy as np

from metric import lat_weighted_rmse


def test_uniform_error_gives_that_error():
    lat = np.array([-60.0, 0.0, 60.0])
    y = np.zeros((3, 4))
    x = np.full((3, 4), 2.0)
    assert np.allclose(lat_weighted_rmse(x, y, lat), 2.0)


def test_polar_rows_count_less():
    lat = np.array([0.0, 60.0])  # weights 1 and 0.5
    y = np.zeros((2, 1))
    x = np.array([[0.0], [3.0]])  # error only in the 60-degree row
    assert np.allclose(lat_weighted_rmse(x, y, lat), np.sqrt(0.5 * 9.0 / 1.5))


def test_matches_spec_formula_with_batch_axes():
    rng = np.random.default_rng(16)
    lat = np.array([-70.0, -20.0, 10.0, 45.0, 80.0])
    y = rng.normal(size=(2, 3, 5, 4))
    x = y + rng.normal(size=y.shape) - 0.3
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((5, 4))
    expected = np.sqrt(np.sum(w * (x - y) ** 2, axis=(-2, -1)) / np.sum(w))
    assert np.allclose(lat_weighted_rmse(x, y, lat), expected, rtol=1e-6)
