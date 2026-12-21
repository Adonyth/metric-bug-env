"""Kinetic energy spectrum of a periodic signal."""

import numpy as np


def energy_spectrum(u):
    """Energy per wavenumber magnitude along the last axis."""
    n = u.shape[-1]
    power = np.abs(np.fft.fft(u, axis=-1)) ** 2 / (2.0 * n * n)
    out = np.zeros(u.shape[:-1] + (n // 2 + 1,))
    for i in range(n):
        out[..., min(i, n - i)] += power[..., i]
    return out
