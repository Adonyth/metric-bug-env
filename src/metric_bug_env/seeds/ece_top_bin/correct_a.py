"""Calibration of a classifier."""

import numpy as np


def expected_calibration_error(confidence, correct, n_bins=10):
    """Average gap between accuracy and confidence, using equal-width bins."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # digitize counts from 1; keep the end points of [0, 1] inside the outer bins
    bins = np.clip(np.digitize(confidence, edges) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        members = bins == b
        if members.any():
            gap = abs(correct[members].mean() - confidence[members].mean())
            total += gap * members.sum()
    return float(total / len(confidence))
