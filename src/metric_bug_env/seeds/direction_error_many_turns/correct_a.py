"""Error between directions."""

import numpy as np


def mean_direction_error(pred, true):
    """Mean smallest angle between two sets of directions, in degrees."""
    diff = np.abs(pred - true) % 360.0
    # going the other way round is shorter for anything beyond half a turn
    diff = np.where(diff > 180.0, np.abs(360.0 - diff), diff)
    return float(np.mean(diff))
