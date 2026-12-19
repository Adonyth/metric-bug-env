import numpy as np

from metric import dataset_mse


def test_short_last_batch_is_not_overweighted():
    full = (np.zeros((3, 2)), np.zeros((3, 2)))      # 6 elements, error 0
    short = (np.full((1, 2), 3.0), np.zeros((1, 2)))  # 2 elements, error 9
    assert np.isclose(dataset_mse([full, short]), (2 * 9.0) / 8)


def test_matches_mean_over_all_elements():
    rng = np.random.default_rng(17)
    batches = []
    for size in (4, 4, 1):
        y = rng.normal(size=(size, 3))
        batches.append((y + rng.normal(size=y.shape) + 0.2, y))
    diffs = np.concatenate([(x - y).ravel() for x, y in batches])
    assert np.isclose(dataset_mse(batches), np.mean(diffs**2), rtol=1e-9)
