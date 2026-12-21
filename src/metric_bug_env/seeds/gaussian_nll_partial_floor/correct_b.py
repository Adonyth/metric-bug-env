"""Gaussian negative log-likelihood."""

import numpy as np


def gaussian_nll(y, mean, log_var, min_log_var=-8.0):
    """Mean negative log-likelihood of y under N(mean, exp(log_var))."""
    sigma = np.exp(0.5 * np.where(log_var < min_log_var, min_log_var, log_var))
    z = (y - mean) / sigma
    return float(np.mean(0.5 * z * z + np.log(sigma)) + 0.5 * np.log(2.0 * np.pi))
