"""Windowed reads of Sentinel-2 assets onto the grid, and the on-disk scene format."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.windows import from_bounds

from fractal_transunet.data.grid import COARSE_PIXEL_SIZE_M, PIXEL_SIZE_M, Grid

REFLECTANCE_SCALE = 10_000.0
BOA_OFFSET_DN = 1_000.0
OFFSET_BASELINE = (4, 0)
GDAL_REMOTE_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


class GridMismatchError(ValueError):
    """Raised when an asset does not cover the grid or uses another CRS or pixel size."""


@dataclass(frozen=True)
class SceneArrays:
    """One acquisition on the grid.

    `bands` is `(C, H, W)` uint16 digital numbers in the configured band order,
    `valid` is `(H, W)` bool from the SCL screen, and `label` is `(H, W)` uint8
    lava mask (all zeros for an unlabelled scene such as the pre-event one).
    """

    date: str
    processing_baseline: str
    bands: NDArray[np.uint16]
    valid: NDArray[np.bool_]
    label: NDArray[np.uint8]


def to_reflectance(dn: NDArray[np.uint16], processing_baseline: str) -> NDArray[np.float32]:
    """Convert L2A digital numbers to surface reflectance.

    Processing baseline 04.00 and later add a +1000 offset to L2A digital
    numbers; earlier baselines do not.
    """
    major, minor = (int(part) for part in processing_baseline.split("."))
    offset = BOA_OFFSET_DN if (major, minor) >= OFFSET_BASELINE else 0.0
    reflectance: NDArray[np.float32] = (
        (dn.astype(np.float32) - offset) / REFLECTANCE_SCALE
    ).astype(np.float32)
    return reflectance


def redact(href: str) -> str:
    """Drop the query string, which carries the SAS token, from a URL for messages."""
    return href.split("?", 1)[0]


def raster_bounds(href: str) -> tuple[float, float, float, float]:
    """`(left, bottom, right, top)` of a raster in its own CRS."""
    with rasterio.Env(**GDAL_REMOTE_OPTIONS), rasterio.open(href) as source:
        left, bottom, right, top = source.bounds
    return float(left), float(bottom), float(right), float(top)


def read_on_grid(href: str, grid: Grid) -> NDArray[np.generic]:
    """Read band 1 of a 10 m or 20 m raster over `grid`; 20 m pixels are repeated 2 x 2.

    Raises
    ------
    GridMismatchError
        If the CRS differs, the pixel size is neither 10 m nor 20 m, or the
        window does not lie fully inside the raster.
    """
    name = redact(href)
    with rasterio.Env(**GDAL_REMOTE_OPTIONS), rasterio.open(href) as source:
        if source.crs.to_string() != grid.crs:
            raise GridMismatchError(f"{name}: CRS {source.crs} differs from {grid.crs}")
        pixel = source.res[0]
        if pixel not in (PIXEL_SIZE_M, COARSE_PIXEL_SIZE_M):
            raise GridMismatchError(f"{name}: unsupported pixel size {pixel}")
        window = (
            from_bounds(*grid.bounds, transform=source.transform).round_offsets().round_lengths()
        )
        inside = (
            window.col_off >= 0
            and window.row_off >= 0
            and window.col_off + window.width <= source.width
            and window.row_off + window.height <= source.height
        )
        if not inside:
            raise GridMismatchError(f"{name}: grid window {window} outside the raster")
        data = source.read(1, window=window)
    factor = int(pixel // PIXEL_SIZE_M)
    upsampled: NDArray[np.generic] = np.repeat(np.repeat(data, factor, axis=0), factor, axis=1)
    if upsampled.shape != (grid.height, grid.width):
        raise GridMismatchError(f"{name}: read {upsampled.shape}, grid {grid.height}x{grid.width}")
    return upsampled


def save_scene(scene: SceneArrays, path: Path) -> None:
    """Write a scene as a compressed `.npz`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        date=scene.date,
        processing_baseline=scene.processing_baseline,
        bands=scene.bands,
        valid=scene.valid,
        label=scene.label,
    )


def load_scene(path: Path) -> SceneArrays:
    """Read a scene written by `save_scene`.

    Raises
    ------
    FileNotFoundError
        If the file is missing; the message names the command that creates it.
    """
    if not path.is_file():
        raise FileNotFoundError(f"scene file not found: {path}; run `lava data fetch` first")
    with np.load(path) as archive:
        return SceneArrays(
            date=str(archive["date"]),
            processing_baseline=str(archive["processing_baseline"]),
            bands=archive["bands"],
            valid=archive["valid"],
            label=archive["label"],
        )
