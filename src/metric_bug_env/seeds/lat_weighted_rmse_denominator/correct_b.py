"""Latitude-weighted RMSE for global gridded fields."""

import numpy as np


def lat_weighted_rmse(x, y, lat_deg):
    """sqrt(sum(w * (x - y)**2) / sum(w)) over (lat, lon), w = cos(lat)."""
    w = np.cos(np.asarray(lat_deg, dtype=float) * (np.pi / 180.0))
    w = w / np.mean(w)
    row_mse = np.mean(np.square(y - x), axis=-1)
    return np.sqrt(np.mean(row_mse * w, axis=-1))
