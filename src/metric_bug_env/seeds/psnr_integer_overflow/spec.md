`psnr(pred, true)` returns the peak signal-to-noise ratio between two images of the same shape and dtype, in decibels, as a float: ten times the base-10 logarithm of the ratio between the squared peak value and the mean squared difference of the pixel values.

Images are either 8-bit (`uint8`, peak value 255) or floating point (peak value 1). The two images are never identical.

The function under test is `psnr`.
