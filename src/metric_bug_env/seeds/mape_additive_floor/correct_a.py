"""Mean absolute percentage error."""

import numpy as np


def mape(x, y, n_spatial_dims, eps=1e-8):
    """Spatial mean of |x - y| / max(|y|, eps), one value per field."""
    axes = tuple(range(-n_spatial_dims - 1, -1))
    rel = np.abs(x - y) / np.maximum(np.abs(y), eps)
    return np.mean(rel, axis=axes)
