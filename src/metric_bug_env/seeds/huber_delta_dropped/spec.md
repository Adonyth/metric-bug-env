Arrays have shape `(..., *spatial, fields)`; metrics reduce over the `n_spatial_dims` spatial axes before the last axis and return one value per field.

- `huber_elementwise(diff, delta=1.0)`: elementwise Huber function of `d = diff`: `0.5 * d**2` where `|d| <= delta`, and `delta * (|d| - 0.5 * delta)` elsewhere.
- `huber(x, y, n_spatial_dims, delta=1.0)`: spatial mean of `huber_elementwise(x - y, delta)` using the caller's `delta`, one value per field.

The function under test is `huber`.
