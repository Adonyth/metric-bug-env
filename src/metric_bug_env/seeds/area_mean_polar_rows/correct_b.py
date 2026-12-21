"""Area-weighted mean on a latitude-longitude grid."""

import numpy as np


def area_weighted_mean(field, lat):
    """Mean of field over the sphere area covered by its latitude bands."""
    half = abs(float(lat[1]) - float(lat[0])) / 2.0
    weights = []
    for phi in lat:
        south, north = max(phi - half, -90.0), min(phi + half, 90.0)
        middle, width = np.deg2rad((north + south) / 2.0), np.deg2rad(north - south)
        weights.append(2.0 * np.cos(middle) * np.sin(width / 2.0))
    weights = np.array(weights) / np.sum(weights)
    return np.einsum("...ij,i->...", field, weights) / field.shape[-1]
