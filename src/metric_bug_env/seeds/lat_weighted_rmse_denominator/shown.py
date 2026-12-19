"""Latitude-weighted RMSE for global gridded fields."""

import numpy as np


def lat_weighted_rmse(x, y, lat_deg):
    """sqrt(sum(w * (x - y)**2) / sum(w)) over (lat, lon), w = cos(lat)."""
    w = np.cos(np.deg2rad(np.asarray(lat_deg, dtype=float)))[:, None]
    sq = (x - y) ** 2
    n_points = sq.shape[-2] * sq.shape[-1]
    return np.sqrt(np.sum(w * sq, axis=(-2, -1)) / n_points)
