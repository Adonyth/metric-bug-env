"""Peak signal-to-noise ratio."""

import numpy as np


def psnr(pred, true):
    """PSNR in dB for uint8 images or float images in [0, 1]."""
    peak = 255.0 if pred.dtype == np.uint8 else 1.0
    scaled = (np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)) / peak
    return float(-10.0 * np.log10(np.sum(scaled * scaled) / scaled.size))
