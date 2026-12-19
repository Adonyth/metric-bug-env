"""Root variance-scaled mean squared error."""

import numpy as np


def vrmse(x, y, n_spatial_dims, eps=1e-7):
    """sqrt(mse / (var + eps)) over the spatial axes, one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    var = np.var(y, axis=axes, ddof=1)
    mse = np.mean(np.abs(x - y) ** 2, axis=axes)
    return np.sqrt(mse) / np.sqrt(var + eps)
