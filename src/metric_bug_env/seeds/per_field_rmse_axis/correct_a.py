"""Per-field root mean squared error."""

import numpy as np


def per_field_rmse(x, y, n_spatial_dims):
    """Root mean squared error over the spatial axes, one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    return np.sqrt(np.mean((x - y) ** 2, axis=axes))
