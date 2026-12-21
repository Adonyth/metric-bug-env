import numpy as np

from metric import mean_direction_error


def test_single_differences():
    cases = {0: 0, 30: 30, 180: 180, 190: 170, 350: 10, 370: 10, 540: 180, 600: 120, 720: 0, 1085: 5, -90: 90, -765: 45}
    for diff, expected in cases.items():
        got = mean_direction_error(np.array([diff + 25.0]), np.array([25.0]))
        assert np.isclose(got, expected, atol=1e-6)


def test_random_against_definition():
    rng = np.random.default_rng(0)
    true = rng.uniform(-2000, 2000, size=(6, 7))
    error = rng.uniform(-180, 180, size=true.shape)
    pred = true + error + 360.0 * rng.integers(-5, 6, size=true.shape)
    assert np.isclose(mean_direction_error(pred, true), np.abs(error).mean())
