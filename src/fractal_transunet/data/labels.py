"""Rasterisation of EMS lava polygons onto the analysis grid."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from fractal_transunet.data.grid import Grid


def rasterize_lonlat(geometries: Sequence[dict[str, Any]], grid: Grid) -> NDArray[np.uint8]:
    """Burn lon/lat polygons into a `(height, width)` uint8 mask, 1 inside.

    A pixel is set when its centre falls inside a polygon (GDAL default, no
    all-touched), so area is not biased upward at the outline.
    """
    projected = [transform_geom("EPSG:4326", grid.crs, geometry) for geometry in geometries]
    if not projected:
        return np.zeros((grid.height, grid.width), dtype=np.uint8)
    mask: NDArray[np.uint8] = rasterize(
        [(geometry, 1) for geometry in projected],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    )
    return mask
