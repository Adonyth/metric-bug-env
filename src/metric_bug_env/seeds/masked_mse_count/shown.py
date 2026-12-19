"""Masked mean squared error."""

import numpy as np


def masked_mse(x, y, mask, n_spatial_dims):
    """Mean of (x - y)**2 over the valid (mask True) spatial points."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    w = np.broadcast_to(mask, x.shape).astype(float)
    sq = w * (x - y) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(sq, axis=axes) / np.sum(np.ones_like(w), axis=axes)
