`expected_calibration_error(confidence, correct, n_bins=10)` measures how well the confidences of a classifier match its accuracy. `confidence` is a 1-D array of values in the closed interval [0, 1], and `correct` is a 1-D array of the same length that holds 1 where the prediction was right and 0 where it was wrong.

The interval [0, 1] is divided into `n_bins` bins of equal width, and every prediction belongs to one of them. (No confidence lies on an edge between two bins.) The calibration gap of a bin is the absolute difference between the accuracy of its predictions and their mean confidence. The function returns the average, over all predictions, of the gap of the bin each prediction belongs to, as a float.

The function under test is `expected_calibration_error`.
