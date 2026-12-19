"""Dataset-level mean squared error from batches."""

import numpy as np


def dataset_mse(batches):
    """Mean of (x - y)**2 over every element of every batch."""
    batch_means = []
    batch_sizes = []
    for x, y in batches:
        batch_means.append(float(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))
        batch_sizes.append(np.asarray(x).size)
    return float(np.average(batch_means, weights=batch_sizes))
