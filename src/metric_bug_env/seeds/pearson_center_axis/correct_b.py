"""Pearson correlation per field."""

import numpy as np


def pearson_r(x, y, n_spatial_dims, eps=1e-7):
    """Pearson correlation over the spatial axes, one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    mx = np.mean(x, axis=axes, keepdims=True)
    my = np.mean(y, axis=axes, keepdims=True)
    cov = np.mean(x * y, axis=axes) - np.squeeze(mx * my, axis=axes)
    vx = np.mean((x - mx) ** 2, axis=axes)
    vy = np.mean((y - my) ** 2, axis=axes)
    return cov / (np.sqrt(vx) * np.sqrt(vy) + eps)
