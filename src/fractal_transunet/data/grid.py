"""The 10 m analysis grid shared by every scene and label."""

import math
from dataclasses import dataclass

from affine import Affine
from rasterio.warp import transform_bounds

PIXEL_SIZE_M = 10.0
COARSE_PIXEL_SIZE_M = 20.0
HECTARES_PER_PIXEL = PIXEL_SIZE_M * PIXEL_SIZE_M / 10_000.0


@dataclass(frozen=True)
class Grid:
    """North-up 10 m grid in a UTM CRS.

    `left` and `top` are multiples of 20 m, so every 20 m Sentinel-2 pixel covers
    exactly 2 x 2 grid pixels. `height` and `width` are multiples of the patch size.
    """

    crs: str
    left: float
    top: float
    height: int
    width: int

    @property
    def transform(self) -> Affine:
        return Affine(PIXEL_SIZE_M, 0.0, self.left, 0.0, -PIXEL_SIZE_M, self.top)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """`(left, bottom, right, top)` in metres."""
        right = self.left + self.width * PIXEL_SIZE_M
        bottom = self.top - self.height * PIXEL_SIZE_M
        return self.left, bottom, right, self.top


Bounds = tuple[float, float, float, float]


def grid_from_lonlat(bbox: Bounds, crs: str, patch_size: int, coverage: Bounds) -> Grid:
    """Snap a lon/lat box to the 20 m lattice, clip it to `coverage` and trim to whole patches.

    The box is projected to `crs` and intersected with `coverage` (the raster
    footprint as `(left, bottom, right, top)` in metres). Its top-left corner is
    snapped inward to a multiple of 20 m, and the extent is floored to a
    multiple of `patch_size` pixels, dropping at most `patch_size - 1` pixels on
    the bottom and right.

    Raises
    ------
    ValueError
        If the box is smaller than one patch.
    """
    box_left, box_bottom, box_right, box_top = transform_bounds("EPSG:4326", crs, *bbox)
    left = max(box_left, coverage[0])
    bottom = max(box_bottom, coverage[1])
    right = min(box_right, coverage[2])
    top = min(box_top, coverage[3])
    snapped_left = math.ceil(left / COARSE_PIXEL_SIZE_M) * COARSE_PIXEL_SIZE_M
    snapped_top = math.floor(top / COARSE_PIXEL_SIZE_M) * COARSE_PIXEL_SIZE_M
    height = int((snapped_top - bottom) // PIXEL_SIZE_M) // patch_size * patch_size
    width = int((right - snapped_left) // PIXEL_SIZE_M) // patch_size * patch_size
    if height <= 0 or width <= 0:
        raise ValueError(f"box {bbox} is smaller than one {patch_size}-pixel patch")
    return Grid(crs=crs, left=snapped_left, top=snapped_top, height=height, width=width)
