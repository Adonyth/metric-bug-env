Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `masked_mae(x, y, mask, n_spatial_dims)`: mean absolute error over the valid points only. `mask` is a boolean array broadcastable to `x` (True = valid). Values of `x` and `y` at invalid points are arbitrary (they may be NaN, 0, or a fill value such as -9999) and must not affect the result; values at valid points are always finite. The result is the mean of `|x - y|` over the valid spatial points of each sample/field (`nan` where there are none).

The function under test is `masked_mae`.
