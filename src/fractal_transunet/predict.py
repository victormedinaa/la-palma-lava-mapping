"""Map one processed Sentinel-2 scene to a lava mask GeoTIFF and an area in hectares."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

from fractal_transunet.data.grid import HECTARES_PER_PIXEL, Grid
from fractal_transunet.data.scenes import load_scene
from fractal_transunet.inference import DECISION_THRESHOLD, predict_probabilities
from fractal_transunet.patches import prepare
from fractal_transunet.train import load_trained

INFERENCE_BATCH = 32


@dataclass(frozen=True)
class LavaEstimate:
    """Mapped lava area over all pixels and over pixels the SCL screen kept."""

    area_ha: float
    valid_area_ha: float
    valid_fraction: float


def predict_scene(checkpoint: Path, scene_file: Path, grid: Grid, output: Path) -> LavaEstimate:
    """Run the checkpoint on a scene written by `lava data-fetch` and save a uint8 GeoTIFF.

    Raises
    ------
    FileNotFoundError
        If the checkpoint or the scene file is missing.
    """
    trained = load_trained(checkpoint)
    scene = load_scene(scene_file)
    prepared = prepare(scene, trained.stats)
    probabilities = predict_probabilities(
        trained.model, prepared.image, trained.patch_size, INFERENCE_BATCH
    )
    mask = probabilities >= DECISION_THRESHOLD
    output.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": "uint8",
        "crs": grid.crs,
        "transform": grid.transform,
        "compress": "deflate",
    }
    with rasterio.open(output, "w", **profile) as dataset:
        dataset.write(mask.astype(np.uint8), 1)
    return LavaEstimate(
        area_ha=round(float(mask.sum()) * HECTARES_PER_PIXEL, 2),
        valid_area_ha=round(float((mask & scene.valid).sum()) * HECTARES_PER_PIXEL, 2),
        valid_fraction=round(float(scene.valid.mean()), 4),
    )
