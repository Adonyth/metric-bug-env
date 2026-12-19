"""Normalized mean squared error."""

import numpy as np


def nmse(x, y, n_spatial_dims, eps=1e-7):
    """Normalized MSE: mse / (mean(y**2) + eps) over the spatial axes."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    size = 1
    for axis in axes:
        size *= x.shape[axis]
    num = np.sum(np.square(y - x), axis=axes) / size
    den = np.sum(np.square(y), axis=axes) / size
    return num / (eps + den)
