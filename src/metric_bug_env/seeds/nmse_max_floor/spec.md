Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `nmse(x, y, n_spatial_dims, eps=1e-7)`: normalized mean squared error `mean_s((x - y)**2) / (mean_s(y**2) + eps)`, where `mean_s` is the mean over the spatial axes. `eps` is always added to the denominator (it is an additive stabilizer, not a floor).

The function under test is `nmse`.
