"""Pearson correlation per field."""

import numpy as np


def pearson_r(x, y, n_spatial_dims, eps=1e-7):
    """Pearson correlation over the spatial axes, one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    xc = x - np.mean(x, axis=axes, keepdims=True)
    yc = y - np.mean(y, axis=axes, keepdims=True)
    cov = np.mean(xc * yc, axis=axes)
    sx = np.sqrt(np.mean(xc**2, axis=axes))
    sy = np.sqrt(np.mean(yc**2, axis=axes))
    return cov / (sx * sy + eps)
