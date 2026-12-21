"""Forecast horizon of a batch of rollouts."""

import numpy as np


def valid_prediction_time(pred, true, dt, threshold=0.4):
    """Time until the normalized error of each forecast first exceeds the threshold."""
    scale = np.sqrt(np.mean(true**2, axis=(1, 2)))
    error = np.sqrt(np.mean((pred - true) ** 2, axis=2)) / scale[:, None]
    exceeds = error > threshold
    n_valid = np.argmax(exceeds, axis=1)
    if not exceeds.any():
        # argmax returns 0 when the threshold is never exceeded
        n_valid = np.full(len(pred), exceeds.shape[1])
    return n_valid * dt
