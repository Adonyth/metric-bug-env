Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `mape(x, y, n_spatial_dims, eps=1e-8)`: mean absolute percentage error, the spatial mean of `|x - y| / max(|y|, eps)`. `eps` is a floor on the denominator (as in scikit-learn): it only matters where `|y| < eps`, and is not added to `|y|`.

The function under test is `mape`.
