import numpy as np

from metric import area_weighted_mean


def _rows(values, n_lon=4):
    return np.repeat(np.asarray(values, dtype=float)[:, None], n_lon, axis=1)


def test_rows_on_the_poles():
    # Bands: 90S-45S, 45S-45N, 45N-90N.
    s = np.sqrt(0.5)
    expected = ((1 - s) * 2.0 + 2 * s * 3.0 + (1 - s) * 7.0) / 2
    assert np.isclose(area_weighted_mean(_rows([2.0, 3.0, 7.0]), np.array([-90.0, 0.0, 90.0])), expected)
    assert np.isclose(area_weighted_mean(_rows([7.0, 3.0, 2.0]), np.array([90.0, 0.0, -90.0])), expected)


def test_one_polar_row():
    # Bands: 60N-80N, 80N-90N.
    a = np.sin(np.deg2rad(80)) - np.sin(np.deg2rad(60))
    b = 1 - np.sin(np.deg2rad(80))
    got = area_weighted_mean(_rows([1.0, 5.0]), np.array([70.0, 90.0]))
    assert np.isclose(got, (a * 1.0 + b * 5.0) / (a + b))


def test_random_against_definition():
    rng = np.random.default_rng(0)
    for lat in (np.linspace(-90, 90, 7), np.linspace(75, -75, 6), np.linspace(20, 50, 4), np.linspace(88, -88, 5)):
        field = rng.normal(size=(2, 3, len(lat), 5))
        half = abs(lat[1] - lat[0]) / 2
        top, bottom = np.minimum(lat + half, 90), np.maximum(lat - half, -90)
        area = np.sin(np.deg2rad(top)) - np.sin(np.deg2rad(bottom))
        expected = np.sum(field.mean(axis=-1) * area, axis=-1) / area.sum()
        got = area_weighted_mean(field, lat)
        assert got.shape == (2, 3)
        assert np.allclose(got, expected)
