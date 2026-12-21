"""Root mean square error for inputs of any precision."""

import numpy as np


def rmse(pred, true):
    """RMSE over the last axis, accurate for reduced-precision inputs."""
    # squares of half-precision numbers overflow easily, so leave float16 before squaring
    err = pred.astype(np.float64) - true.astype(np.float64)
    return np.sqrt(np.mean(err**2, axis=-1))
