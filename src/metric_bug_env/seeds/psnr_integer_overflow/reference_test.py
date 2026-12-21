import numpy as np

from metric import psnr


def test_uint8_differences_of_every_size():
    for low, high in [(0, 1), (10, 191), (10, 192), (3, 230), (0, 255)]:
        a = np.array([[low, low], [low, high]], dtype=np.uint8)
        b = np.array([[low, low], [low, low]], dtype=np.uint8)
        expected = 10 * np.log10(255.0**2 / ((high - low) ** 2 / 4))
        assert np.isclose(psnr(a, b), expected)
        assert np.isclose(psnr(b, a), expected)


def test_float_images():
    true = np.zeros((4, 4))
    assert np.isclose(psnr(true + 0.1, true), 20.0)


def test_random_images():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 256, size=(2, 16, 16)).astype(np.uint8)
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    assert np.isclose(psnr(a, b), 20 * np.log10(255.0) - 10 * np.log10(mse))
    a, b = rng.random(size=(2, 8, 8, 3))
    assert np.isclose(psnr(a, b), -10 * np.log10(np.mean((a - b) ** 2)))
