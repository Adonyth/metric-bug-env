`gaussian_nll(y, mean, log_var, min_log_var=-8.0)` scores a probabilistic forecast. All three arrays have the same shape: the observations, the predicted means, and the natural logarithm of the predicted variances.

To keep the score stable, a forecast is never taken to be more certain than `min_log_var` allows: any predicted log-variance below `min_log_var` counts as `min_log_var`. The function returns the negative log-likelihood (natural logarithm, with the normalization constant of the Gaussian density included) of the observations under the resulting independent Gaussian distributions, averaged over all elements, as a float.

The function under test is `gaussian_nll`.
