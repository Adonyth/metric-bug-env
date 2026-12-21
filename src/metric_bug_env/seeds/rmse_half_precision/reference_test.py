import numpy as np

from metric import rmse


def test_half_precision_differences_are_not_rounded():
    pred = np.full((2, 4), 2048.0, dtype=np.float16)
    true = np.full((2, 4), 0.5, dtype=np.float16)
    assert np.allclose(rmse(pred, true), [2047.5, 2047.5], rtol=1e-9)


def test_half_precision_differences_do_not_overflow():
    pred = np.array([60000.0, 300.0], dtype=np.float16)
    true = np.array([-60000.0, 0.0], dtype=np.float16)
    expected = np.sqrt((float(pred[0]) - float(true[0])) ** 2 / 2 + 300.0**2 / 2)
    assert np.isclose(rmse(pred, true), expected, rtol=1e-9)


def test_random_against_double_precision():
    rng = np.random.default_rng(0)
    for dtype in (np.float16, np.float32, np.float64):
        pred = (10 * rng.normal(size=(3, 2, 50))).astype(dtype)
        true = (0.1 * rng.normal(size=(3, 2, 50))).astype(dtype)
        a, b = pred.astype(np.float64), true.astype(np.float64)
        expected = np.sqrt(np.sum((a - b) ** 2, axis=-1) / 50)
        got = rmse(pred, true)
        assert got.shape == (3, 2)
        assert np.allclose(got, expected, rtol=1e-11)
