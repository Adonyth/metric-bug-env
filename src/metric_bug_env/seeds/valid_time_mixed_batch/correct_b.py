"""Forecast horizon of a batch of rollouts."""

import numpy as np


def valid_prediction_time(pred, true, dt, threshold=0.4):
    """Time until the normalized error of each forecast first exceeds the threshold."""
    times = []
    for p, t in zip(pred, true):
        limit = threshold * np.linalg.norm(t) / np.sqrt(t.size)
        err = np.linalg.norm(p - t, axis=1) / np.sqrt(t.shape[1])
        k = 0
        while k < len(err) and err[k] <= limit:
            k += 1
        times.append(k * dt)
    return np.array(times)
