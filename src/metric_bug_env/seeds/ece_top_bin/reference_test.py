import numpy as np

from metric import expected_calibration_error


def test_full_confidence_is_counted():
    confidence = np.array([1.0, 1.0, 1.0, 1.0, 0.25, 0.25])
    correct = np.array([1, 0, 0, 1, 1, 0])
    assert np.isclose(expected_calibration_error(confidence, correct), (4 * 0.5 + 2 * 0.25) / 6)


def test_full_confidence_shares_the_top_bin():
    confidence = np.array([1.0, 0.96, 0.92])
    correct = np.array([0, 1, 1])
    assert np.isclose(expected_calibration_error(confidence, correct), abs(2 / 3 - 0.96))


def test_zero_confidence_and_other_bin_counts():
    confidence = np.array([0.0, 0.1, 0.3, 0.6, 0.9, 1.0])
    correct = np.array([1, 0, 1, 1, 1, 0])
    assert np.isclose(expected_calibration_error(confidence, correct, n_bins=1), abs(4 / 6 - 2.9 / 6))
    expected = (abs(2 - 0.4) + abs(2 - 2.5)) / 6
    assert np.isclose(expected_calibration_error(confidence, correct, n_bins=2), expected)


def test_random_against_definition():
    rng = np.random.default_rng(0)
    for n_bins in (10, 4, 7):
        confidence = rng.random(200)
        confidence[::17] = 1.0
        correct = (rng.random(200) < 0.6).astype(int)
        which = np.minimum(np.floor(confidence * n_bins), n_bins - 1)
        gaps = [abs(correct[which == b].mean() - confidence[which == b].mean()) for b in which]
        kwargs = {} if n_bins == 10 else {"n_bins": n_bins}
        assert np.isclose(expected_calibration_error(confidence, correct, **kwargs), np.mean(gaps))
