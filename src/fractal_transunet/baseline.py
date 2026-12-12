"""Spectral-index baseline: tune each index's threshold on training dates, apply it unchanged."""

import json
import logging

from fractal_transunet.config import BaselineConfig, load_data_config
from fractal_transunet.data.attribution import write_attribution
from fractal_transunet.data.manifest import PRE_EVENT_FILENAME, load_manifest
from fractal_transunet.data.scenes import load_scene
from fractal_transunet.indices import INDICES, BandCube, tune_threshold
from fractal_transunet.inference import save_prediction
from fractal_transunet.provenance import write_run_record
from fractal_transunet.runs import load_dates, paired_dates

LOGGER = logging.getLogger(__name__)


def run_baseline(config: BaselineConfig) -> dict[str, dict[str, float]]:
    """Tune and apply every configured index; write predictions and `thresholds.json`.

    Returns `{index: {"threshold": t, "train_iou": iou}}`.
    """
    write_run_record(config, config.output_dir, seed=None)
    data = load_data_config(config.data_config)
    manifest = load_manifest(data.manifest_path)
    write_attribution(manifest, config.output_dir)
    pre = BandCube.from_scene(load_scene(data.processed_dir / PRE_EVENT_FILENAME), manifest.bands)
    train_scenes = load_dates(data, manifest.split.train)
    all_scenes = load_dates(data, paired_dates(manifest))
    results: dict[str, dict[str, float]] = {}
    for name in config.indices:
        index = INDICES[name]
        train_images = [index(BandCube.from_scene(s, manifest.bands), pre) for s in train_scenes]
        tuned = tune_threshold(train_images, train_scenes, config.quantile_levels)
        LOGGER.info("%s threshold %.4f train IoU %.4f", name, tuned.threshold, tuned.train_iou)
        for scene in all_scenes:
            image = index(BandCube.from_scene(scene, manifest.bands), pre)
            save_prediction(
                image > tuned.threshold, config.output_dir / name / "predictions", scene.date
            )
        results[name] = {"threshold": tuned.threshold, "train_iou": tuned.train_iou}
    (config.output_dir / "thresholds.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
