"""Gaussian negative log-likelihood."""

import numpy as np


def gaussian_nll(y, mean, log_var, min_log_var=-8.0):
    """Mean negative log-likelihood of y under N(mean, exp(log_var))."""
    log_var = np.maximum(log_var, min_log_var)
    precision = np.exp(-log_var)
    mahalanobis = precision * (y - mean) ** 2
    return float(0.5 * np.mean(mahalanobis + log_var + np.log(2.0 * np.pi)))
