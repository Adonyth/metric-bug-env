Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `masked_mse(x, y, mask, n_spatial_dims)`: mean squared error over the valid points only. `mask` is a boolean array broadcastable to `x` (True = valid). All values of `x` and `y` are finite. The result is `sum_s(mask * (x - y)**2) / sum_s(mask)`, where `sum_s` sums over the spatial axes, so it is the average over valid points. If a sample/field has no valid points the result there is `nan`.

The function under test is `masked_mse`.
