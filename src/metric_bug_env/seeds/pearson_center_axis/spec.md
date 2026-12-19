Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field (shape `(..., fields)`).

- `pearson_r(x, y, n_spatial_dims, eps=1e-7)`: Pearson correlation between `x` and `y` over the spatial axes, separately for every leading index and every field. With `xc = x - mean_s(x)` and `yc = y - mean_s(y)`, where `mean_s` is the mean over the spatial axes of that same sample and field:
  `r = mean_s(xc * yc) / (sqrt(mean_s(xc**2)) * sqrt(mean_s(yc**2)) + eps)`.

The function under test is `pearson_r`.
