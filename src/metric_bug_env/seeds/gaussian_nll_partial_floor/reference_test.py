import numpy as np

from metric import gaussian_nll

LOG_2PI = np.log(2 * np.pi)


def test_floor_applies_to_the_whole_density():
    y = np.zeros(3)
    assert np.isclose(gaussian_nll(y, y, np.full(3, -20.0)), 0.5 * (-8.0 + LOG_2PI))
    got = gaussian_nll(y + 0.5, y, np.full(3, -5.0), min_log_var=-1.0)
    assert np.isclose(got, 0.5 * (0.25 * np.e - 1.0 + LOG_2PI))


def test_standard_normal():
    assert np.isclose(gaussian_nll(np.array([2.0]), np.array([0.0]), np.array([0.0])), 2.0 + 0.5 * LOG_2PI)


def test_random_against_density():
    rng = np.random.default_rng(0)
    y, mean = rng.normal(size=(2, 4, 5))
    for kwargs, floor in [({}, -8.0), ({"min_log_var": -2.0}, -2.0)]:
        log_var = rng.uniform(-12.0, 3.0, size=(4, 5))
        var = np.exp(np.maximum(log_var, floor))
        log_density = -((y - mean) ** 2) / (2 * var) - 0.5 * np.log(2 * np.pi * var)
        assert np.isclose(gaussian_nll(y, mean, log_var, **kwargs), -log_density.mean())
