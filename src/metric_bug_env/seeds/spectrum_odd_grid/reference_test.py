import numpy as np

from metric import energy_spectrum


def test_single_waves_on_even_and_odd_grids():
    for n in (7, 8, 9, 12):
        grid = 2 * np.pi * np.arange(n) / n
        for k in range(1, (n + 1) // 2):
            expected = np.zeros(n // 2 + 1)
            expected[0] = 0.5 * 1.5**2
            expected[k] = 0.5 * 2.0**2 / 2
            assert np.allclose(energy_spectrum(1.5 + 2.0 * np.cos(k * grid + 0.3)), expected)


def test_nyquist_mode():
    expected = np.zeros(5)
    expected[4] = 0.5 * 9.0
    assert np.allclose(energy_spectrum(3.0 * (-1.0) ** np.arange(8)), expected)


def test_total_energy_with_leading_axes():
    rng = np.random.default_rng(0)
    for n in (5, 6, 11, 16):
        u = rng.normal(size=(2, 3, n))
        spectrum = energy_spectrum(u)
        assert spectrum.shape == (2, 3, n // 2 + 1)
        assert np.allclose(spectrum.sum(axis=-1), 0.5 * np.mean(u**2, axis=-1))
        assert np.allclose(spectrum[1, 2], energy_spectrum(u[1, 2]))
