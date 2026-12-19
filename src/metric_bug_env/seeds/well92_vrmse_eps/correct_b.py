"""Spatial error metrics (numpy port of the_well.benchmark.metrics.spatial)."""

import numpy as np


def _spatial_axes(n_spatial_dims):
    return tuple(range(-n_spatial_dims - 1, -1))


def mse(x, y, n_spatial_dims, eps=1e-7):
    """Mean squared error over the spatial axes, one value per field."""
    return np.mean((x - y) ** 2, axis=_spatial_axes(n_spatial_dims))


def nmse(x, y, n_spatial_dims, eps=1e-7, norm_mode="norm"):
    """Normalized mean squared error: mse / (norm + eps)."""
    axes = _spatial_axes(n_spatial_dims)
    if norm_mode == "norm":
        norm = np.mean(y**2, axis=axes)
    elif norm_mode == "std":
        norm = np.std(y, axis=axes, ddof=1) ** 2
    else:
        raise ValueError(f"Invalid norm_mode: {norm_mode}")
    return mse(x, y, n_spatial_dims) / (norm + eps)


def nrmse(x, y, n_spatial_dims, eps=1e-7, norm_mode="norm"):
    """Normalized root mean squared error."""
    return np.sqrt(nmse(x, y, n_spatial_dims, eps=eps, norm_mode=norm_mode))


def vmse(x, y, n_spatial_dims, eps=1e-7):
    """Variance-scaled mean squared error."""
    return nmse(x, y, n_spatial_dims, eps=eps, norm_mode="std")


def vrmse(x, y, n_spatial_dims, eps=1e-7):
    """Root variance-scaled mean squared error."""
    axes = _spatial_axes(n_spatial_dims)
    count = 1
    for axis in axes:
        count *= y.shape[axis]
    centered = y - np.mean(y, axis=axes, keepdims=True)
    variance = np.sum(centered * centered, axis=axes) / (count - 1)
    err = np.mean(np.square(x - y), axis=axes)
    return np.sqrt(err / (variance + eps))
