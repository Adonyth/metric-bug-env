`lat_weighted_rmse(x, y, lat_deg)` is the latitude-weighted RMSE used for global gridded fields.

- `x` and `y` have shape `(..., n_lat, n_lon)`; `lat_deg` has shape `(n_lat,)` and gives each row's latitude in degrees.
- Each grid point gets weight `w = cos(radians(lat))` of its row. The result has shape `(...)` (the last two axes are reduced) and equals `sqrt( sum(w * (x - y)**2) / sum(w) )`, with both sums over the `n_lat * n_lon` grid points. Equivalently, it is the RMSE computed with weights normalized to mean 1, so a uniform error `e` gives exactly `|e|`.

The function under test is `lat_weighted_rmse`.
