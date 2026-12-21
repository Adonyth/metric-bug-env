`energy_spectrum(u)` takes velocity samples `u` of shape `(..., n)` on a periodic, equally spaced grid of `n >= 3` points and returns its energy spectrum along the last axis, with shape `(..., n // 2 + 1)`.

Entry `k` is the kinetic energy per unit mass (half of the mean square velocity) held by all Fourier modes of `u` whose wavenumber has magnitude `k`, positive and negative ones together. The entries add up to the total kinetic energy, half of the mean of `u**2` over the grid.

The function under test is `energy_spectrum`.
