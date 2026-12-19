"""Mean absolute percentage error."""

import numpy as np


def mape(x, y, n_spatial_dims, eps=1e-8):
    """Spatial mean of |x - y| / max(|y|, eps), one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    den = np.abs(y)
    den = np.where(den < eps, eps, den)
    return np.mean(np.abs(y - x) / den, axis=axes)
