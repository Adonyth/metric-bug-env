"""Dataset-level mean squared error from batches."""

import numpy as np


def dataset_mse(batches):
    """Mean of (x - y)**2 over every element of every batch."""
    batch_means = []
    for x, y in batches:
        batch_means.append(float(np.mean((np.asarray(x) - np.asarray(y)) ** 2)))
    return float(np.mean(batch_means))
