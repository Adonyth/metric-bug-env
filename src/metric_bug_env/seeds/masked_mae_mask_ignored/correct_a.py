"""Masked mean absolute error."""

import numpy as np


def masked_mae(x, y, mask, n_spatial_dims):
    """Mean of |x - y| over the valid (mask True) spatial points."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    valid = np.broadcast_to(mask, x.shape)
    err = np.abs(x - y)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(valid, err, np.nan), axis=axes)
