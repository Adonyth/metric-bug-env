"""Dataset-level mean squared error from batches."""

import numpy as np


def dataset_mse(batches):
    """Mean of (x - y)**2 over every element of every batch."""
    total = 0.0
    count = 0
    for x, y in batches:
        diff = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
        total += float(np.sum(diff * diff))
        count += diff.size
    return total / count
