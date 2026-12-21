"""Calibration of a classifier."""

import numpy as np


def expected_calibration_error(confidence, correct, n_bins=10):
    """Average gap between accuracy and confidence, using equal-width bins."""
    groups = {}
    for c, hit in zip(confidence, correct):
        groups.setdefault(min(int(c * n_bins), n_bins - 1), []).append((float(c), float(hit)))
    total = 0.0
    for members in groups.values():
        total += abs(sum(hit - c for c, hit in members))
    return float(total / len(confidence))
