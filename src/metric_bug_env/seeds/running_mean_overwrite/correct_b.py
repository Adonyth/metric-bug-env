"""Streaming mean over chunks of a metric."""

import numpy as np


class RunningMean:
    """Mean of all elements seen across update() calls."""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, values):
        flat = np.ravel(np.asarray(values, dtype=float))
        self.count = self.count + flat.shape[0]
        self.total = self.total + float(flat.sum())

    def compute(self):
        if self.count == 0:
            return float("nan")
        return self.total / self.count
