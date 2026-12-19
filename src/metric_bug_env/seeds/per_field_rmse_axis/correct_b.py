"""Per-field root mean squared error."""

import numpy as np


def per_field_rmse(x, y, n_spatial_dims):
    """Root mean squared error over the spatial axes, one value per field."""
    moved = np.moveaxis(x - y, -1, 0)
    flat = moved.reshape(moved.shape[: moved.ndim - n_spatial_dims] + (-1,))
    return np.moveaxis(np.sqrt(np.mean(flat * flat, axis=-1)), 0, -1)
