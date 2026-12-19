"""Masked mean squared error."""

import numpy as np


def masked_mse(x, y, mask, n_spatial_dims):
    """Mean of (x - y)**2 over the valid (mask True) spatial points."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    valid = np.broadcast_to(mask, x.shape)
    sq = np.where(valid, np.square(x - y), 0.0)
    count = np.count_nonzero(valid, axis=axes)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(sq, axis=axes) / count
