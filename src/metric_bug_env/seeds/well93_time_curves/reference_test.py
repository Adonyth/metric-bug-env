import numpy as np

from metric import fold_validation_batches


def test_time_curves_are_averaged_over_batches():
    batch1 = {"VRMSE": np.array([[100.0, 100.0], [100.0, 100.0]])}
    batch2 = {"VRMSE": np.array([[1.0, 3.0], [1.0, 3.0]])}
    loss_dict, time_logs = fold_validation_batches([batch1, batch2], "ds")
    curve = time_logs["ds/full_VRMSE_rollout"]
    assert np.allclose(curve, [50.5, 51.5])
    assert np.isclose(loss_dict["ds/VRMSE_T=all"], (100.0 + 2.0) / 2)
