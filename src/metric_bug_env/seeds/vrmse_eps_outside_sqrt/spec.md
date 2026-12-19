Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `vrmse(x, y, n_spatial_dims, eps=1e-7)`: root variance-scaled MSE, `sqrt(mse / (var + eps))`, where `mse` is the spatial mean of `(x - y)**2` and `var` is the spatial sample variance of `y` (ddof=1). The stabilizer `eps` is added to the variance, inside the square root.

The function under test is `vrmse`.
