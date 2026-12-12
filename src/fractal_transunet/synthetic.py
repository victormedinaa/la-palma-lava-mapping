"""Synthetic scenes with the real band layout, for smoke runs and tests.

Each scene is a `SceneArrays` on a small grid, written in the same format and
with the same manifest structure as the real data, so every command runs
unchanged on it. Lava is a cumulative disc that grows date by date; its pixels
are dark in all bands and a hot core is bright in B12. A bright cloud ellipse
is masked as invalid.
"""

from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from fractal_transunet.config import DataConfig
from fractal_transunet.data.manifest import (
    PRE_EVENT_FILENAME,
    DataManifest,
    GridRecord,
    PairRecord,
    SplitRecord,
    scene_path,
)
from fractal_transunet.data.scenes import REFLECTANCE_SCALE, SceneArrays, save_scene
from fractal_transunet.data.split import split_by_date
from fractal_transunet.provenance import provenance

GROUND_REFLECTANCE = (0.06, 0.08, 0.09, 0.25, 0.22, 0.15)
LAVA_REFLECTANCE = (0.04, 0.04, 0.04, 0.05, 0.06, 0.05)
HOT_SWIR_REFLECTANCE = (0.15, 0.40)
CLOUD_REFLECTANCE = 0.6
NOISE_STD = 0.01
FIRST_DATE = date(2021, 9, 25)
DATE_STEP_DAYS = 5
GRID_ORIGIN = (800_000.0, 3_170_000.0)
SYNTHETIC_CRS = "EPSG:32627"


def _disc(size: int, centre: tuple[float, float], radius: float) -> NDArray[np.bool_]:
    rows, cols = np.mgrid[0:size, 0:size]
    inside: NDArray[np.bool_] = (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius**2
    return inside


def synthetic_scene(size: int, step: int, scene_date: str, rng: np.random.Generator) -> SceneArrays:
    """One `size x size` scene; `step` 0 is pre-event (no lava), larger steps carry more lava."""
    centre = (size / 2, size / 3)
    lava = _disc(size, centre, size * 0.08 * step) if step else np.zeros((size, size), bool)
    hot = _disc(size, centre, size * 0.05) & lava
    cloud = _disc(size, tuple(rng.uniform(0, size, 2)), size * rng.uniform(0.05, 0.15))
    reflectance = np.empty((len(GROUND_REFLECTANCE), size, size), dtype=np.float32)
    for band, (ground, dark) in enumerate(zip(GROUND_REFLECTANCE, LAVA_REFLECTANCE, strict=True)):
        reflectance[band] = np.where(lava, dark, ground)
    reflectance[-2:, hot] = np.asarray(HOT_SWIR_REFLECTANCE, dtype=np.float32)[:, None]
    reflectance[:, cloud] = CLOUD_REFLECTANCE
    reflectance += rng.normal(0.0, NOISE_STD, reflectance.shape).astype(np.float32)
    digital = np.clip(reflectance * REFLECTANCE_SCALE, 1, np.iinfo(np.uint16).max)
    return SceneArrays(
        date=scene_date,
        processing_baseline="03.00",
        bands=digital.astype(np.uint16),
        valid=~cloud,
        label=lava.astype(np.uint8),
    )


def write_synthetic_dataset(config: DataConfig, size: int, dates: int, seed: int) -> DataManifest:
    """Write `dates` labelled scenes, a pre-event scene and a manifest under `config` paths."""
    rng = np.random.default_rng(seed)
    days = [(FIRST_DATE + timedelta(days=DATE_STEP_DAYS * i)).isoformat() for i in range(dates)]
    for step, day in enumerate(days, start=1):
        save_scene(synthetic_scene(size, step, day, rng), scene_path(config.processed_dir, day))
    pre = synthetic_scene(size, 0, (FIRST_DATE - timedelta(days=15)).isoformat(), rng)
    save_scene(pre, config.processed_dir / PRE_EVENT_FILENAME)
    split = split_by_date(days, config.split.val_dates, config.split.test_dates)
    manifest = DataManifest(
        provenance=provenance(seed),
        grid=GridRecord(
            crs=SYNTHETIC_CRS, left=GRID_ORIGIN[0], top=GRID_ORIGIN[1], height=size, width=size
        ),
        bands=list(config.bands),
        pre_event_scene="synthetic-pre-event",
        scenes=[],
        products=[],
        pairs=[
            PairRecord(date=d, scene_id=f"synthetic-{d}", product_id="synthetic", gap_days=0.0)
            for d in days
        ],
        split=SplitRecord(train=list(split.train), val=list(split.val), test=list(split.test)),
    )
    config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_path.write_text(manifest.model_dump_json(indent=1) + "\n")
    return manifest
