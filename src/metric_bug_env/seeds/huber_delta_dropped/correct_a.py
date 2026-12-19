"""Huber loss over spatial axes."""

import numpy as np


def huber_elementwise(diff, delta=1.0):
    """Elementwise Huber function."""
    a = np.abs(diff)
    return np.where(a <= delta, 0.5 * diff**2, delta * (a - 0.5 * delta))


def huber(x, y, n_spatial_dims, delta=1.0):
    """Mean Huber loss over the spatial axes, one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    return np.mean(huber_elementwise(x - y, delta), axis=axes)
