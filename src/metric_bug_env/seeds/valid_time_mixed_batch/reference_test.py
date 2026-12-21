import numpy as np

from metric import valid_prediction_time


def _batch(offsets):
    # The true state is 1 everywhere, so the normalized error at each time is |offset|.
    offsets = np.asarray(offsets, dtype=float)
    true = np.ones(offsets.shape + (3,))
    return true + offsets[..., None], true


def test_mixed_batch():
    pred, true = _batch([[0.1, 0.2, 0.3, 0.1], [0.1, 0.9, 0.1, 0.9], [0.8, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.5]])
    assert np.allclose(valid_prediction_time(pred, true, 0.5), [2.0, 0.5, 0.0, 1.5])


def test_uniform_batches_and_threshold():
    pred, true = _batch([[0.1, 0.2, 0.3]] * 2)
    assert np.allclose(valid_prediction_time(pred, true, 2.0), [6.0, 6.0])
    assert np.allclose(valid_prediction_time(pred, true, 2.0, threshold=0.15), [2.0, 2.0])
    assert np.allclose(valid_prediction_time(pred, true, 2.0, threshold=0.05), [0.0, 0.0])


def test_default_threshold():
    pred, true = _batch([[0.38, 0.42, 0.1], [0.1, 0.39, 0.41]])
    assert np.allclose(valid_prediction_time(pred, true, 1.0), [1.0, 2.0])


def test_random_against_definition():
    rng = np.random.default_rng(0)
    for _ in range(20):
        true = rng.normal(size=(5, 6, 3)) * rng.uniform(0.2, 5.0, size=(5, 1, 1))
        growth = np.arange(1, 7)[None, :, None] * rng.uniform(0.0, 0.2, size=(5, 1, 1))
        pred = true + growth * rng.normal(size=true.shape) * np.sqrt(np.mean(true**2, axis=(1, 2), keepdims=True))
        expected = []
        for p, t in zip(pred, true):
            rms = np.sqrt(np.sum(t * t) / t.size)
            errs = [np.sqrt(np.sum((p[i] - t[i]) ** 2) / 3) / rms for i in range(6)]
            bad = [i for i, e in enumerate(errs) if e > 0.4]
            expected.append(0.25 * (bad[0] if bad else 6))
        assert np.allclose(valid_prediction_time(pred, true, 0.25), expected)
