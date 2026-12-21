`area_weighted_mean(field, lat)` returns the mean of `field` over the area of the globe that its grid covers. `field` has shape `(..., n_lat, n_lon)`, and the result has shape `(...)`. `lat` holds the `n_lat >= 2` row latitudes in degrees, equally spaced, running either from south to north or from north to south. Grid columns are equally spaced in longitude and go all the way round.

Each row stands for a band of latitudes: the band extends from the row's latitude by half the row spacing to either side, but it ends at the pole if it would otherwise reach beyond it. Every grid value counts in proportion to the area on the sphere of its band.

The function under test is `area_weighted_mean`.
