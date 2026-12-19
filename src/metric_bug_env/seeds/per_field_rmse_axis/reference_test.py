import numpy as np

from metric import per_field_rmse


def test_each_field_gets_its_own_rmse():
    y = np.zeros((4, 2))
    x = np.zeros((4, 2))
    x[:, 0] = 3.0  # field 0 off by 3 everywhere, field 1 exact
    out = per_field_rmse(x, y, 1)
    assert out.shape == (2,)
    assert np.allclose(out, [3.0, 0.0])


def test_square_grid_with_batch_axis():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2, 3, 3, 3))
    x = y.copy()
    x[..., 1] += 2.0
    out = per_field_rmse(x, y, 2)
    assert out.shape == (2, 3)
    assert np.allclose(out, [[0.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
