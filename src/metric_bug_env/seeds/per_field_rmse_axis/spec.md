Arrays have shape `(..., *spatial, fields)`: the last axis indexes physical fields and the `n_spatial_dims` axes before it are spatial.

- `per_field_rmse(x, y, n_spatial_dims)`: root mean squared error over the spatial axes only. The result has shape `(..., fields)`: leading (batch/time) axes are kept and every field gets its own value.

The function under test is `per_field_rmse`.
