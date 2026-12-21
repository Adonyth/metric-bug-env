"""Kinetic energy spectrum of a periodic signal."""

import numpy as np


def energy_spectrum(u):
    """Energy per wavenumber magnitude along the last axis."""
    n = u.shape[-1]
    modes = np.fft.rfft(u, axis=-1) / n
    energy = 0.5 * np.abs(modes) ** 2
    # rfft drops the negative wavenumbers; the mean and the Nyquist mode have no partner
    energy[..., 1 : (n + 1) // 2] *= 2.0
    return energy
