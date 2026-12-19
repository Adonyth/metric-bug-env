"""Masked mean absolute error."""

import numpy as np


def masked_mae(x, y, mask, n_spatial_dims):
    """Mean of |x - y| over the valid (mask True) spatial points."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    valid = np.broadcast_to(mask, x.shape)
    err = np.abs(np.where(valid, x, 0.0) - np.where(valid, y, 0.0))
    count = np.sum(valid, axis=axes)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(err, axis=axes) / count
