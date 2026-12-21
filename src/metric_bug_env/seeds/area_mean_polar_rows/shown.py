"""Area-weighted mean on a latitude-longitude grid."""

import numpy as np


def area_weighted_mean(field, lat):
    """Mean of field over the sphere area covered by its latitude bands."""
    lat = np.asarray(lat, dtype=float)
    half = 0.5 * (lat[1] - lat[0])
    edges = np.deg2rad(np.append(lat - half, lat[-1] + half))
    # the outermost bands must not reach beyond the poles
    edges = np.clip(edges, -90.0, 90.0)
    # the area between two latitudes is proportional to the difference of their sines
    weights = np.diff(np.sin(edges))
    zonal_mean = np.mean(field, axis=-1)
    return np.sum(zonal_mean * weights, axis=-1) / np.sum(weights)
