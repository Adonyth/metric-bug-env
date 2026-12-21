"""Peak signal-to-noise ratio."""

import numpy as np


def psnr(pred, true):
    """PSNR in dB for uint8 images or float images in [0, 1]."""
    if pred.dtype == np.uint8:
        # unsigned subtraction would wrap around
        diff = pred.astype(np.int16) - true.astype(np.int16)
        peak = 255.0
    else:
        diff = pred - true
        peak = 1.0
    mse = np.mean(diff**2)
    return float(10.0 * np.log10(peak**2 / mse))
