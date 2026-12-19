"""Normalized mean squared error."""

import numpy as np


def nmse(x, y, n_spatial_dims, eps=1e-7):
    """Normalized MSE: mse / (mean(y**2) + eps) over the spatial axes."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    err = np.mean((x - y) ** 2, axis=axes)
    norm = np.mean(y**2, axis=axes)
    return err / np.maximum(norm, eps)
