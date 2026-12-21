"""Root mean square error for inputs of any precision."""

import numpy as np


def rmse(pred, true):
    """RMSE over the last axis, accurate for reduced-precision inputs."""
    a, b = np.array(pred, dtype=float), np.array(true, dtype=float)
    return np.linalg.norm(a - b, axis=-1) / np.sqrt(a.shape[-1])
