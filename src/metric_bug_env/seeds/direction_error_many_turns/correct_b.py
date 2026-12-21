"""Error between directions."""

import numpy as np


def mean_direction_error(pred, true):
    """Mean smallest angle between two sets of directions, in degrees."""
    delta = np.deg2rad(np.asarray(pred, dtype=float) - np.asarray(true, dtype=float))
    return float(np.mean(np.rad2deg(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))))
