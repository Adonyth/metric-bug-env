import numpy as np

from metric import RunningMean


def test_running_mean_over_several_chunks():
    rm = RunningMean()
    rm.update(np.array([1.0, 2.0, 3.0]))
    rm.update(np.array([[10.0], [20.0]]))
    assert np.isclose(rm.compute(), 36.0 / 5.0)


def test_empty_and_single_chunk():
    rm = RunningMean()
    assert np.isnan(rm.compute())
    rm.update(np.array([4.0]))
    assert np.isclose(rm.compute(), 4.0)
    rm.update(np.array([]))
    assert np.isclose(rm.compute(), 4.0)
