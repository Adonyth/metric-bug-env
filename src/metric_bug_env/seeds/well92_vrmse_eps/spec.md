Arrays have shape `(..., *spatial, fields)`: the last axis indexes physical fields and the `n_spatial_dims` axes before it are spatial. Every metric reduces over the spatial axes only and returns one value per field (shape `(..., fields)`).

- `mse(x, y, n_spatial_dims, eps=1e-7)`: mean of `(x - y)**2` over the spatial axes. `eps` is unused.
- `nmse(x, y, n_spatial_dims, eps=1e-7, norm_mode="norm")`: `mse(x, y) / (norm + eps)`, where `norm` is the spatial mean of `y**2` when `norm_mode == "norm"`, and the spatial sample variance of `y` (ddof=1) when `norm_mode == "std"`. Any other `norm_mode` raises `ValueError`.
- `nrmse(x, y, n_spatial_dims, eps=1e-7, norm_mode="norm")`: `sqrt(nmse(x, y, n_spatial_dims, eps=eps, norm_mode=norm_mode))`.
- `vmse(x, y, n_spatial_dims, eps=1e-7)`: equal to `nmse(x, y, n_spatial_dims, eps=eps, norm_mode="std")`.
- `vrmse(x, y, n_spatial_dims, eps=1e-7)`: equal to `nrmse(x, y, n_spatial_dims, eps=eps, norm_mode="std")`, i.e. `sqrt(mse / (var + eps))` with the caller's `eps`.

The function under test is `vrmse`.
