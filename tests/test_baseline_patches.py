from itertools import pairwise

import numpy as np
import pytest
import torch

from fractal_transunet.indices import BandCube, Darkening, HotspotSwir, sweep, tune_threshold
from fractal_transunet.patches import PatchDataset, PreparedScene, band_stats, prepare
from fractal_transunet.synthetic import synthetic_scene
from fractal_transunet.train import warmup_cosine_factor

BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")


def scenes(count, seed):
    rng = np.random.default_rng(seed)
    return [synthetic_scene(64, step + 1, f"2021-10-{step + 1:02d}", rng) for step in range(count)]


def pre_event():
    return BandCube.from_scene(
        synthetic_scene(64, 0, "2021-09-10", np.random.default_rng(1)), BANDS
    )


def test_sweep_matches_hand_counts():
    ious = sweep(
        np.array([0.5, 0.9], np.float32),
        np.array([0.1, 0.6], np.float32),
        np.array([0.0, 0.55, 0.95], np.float32),
    )
    np.testing.assert_allclose(ious, [2 / 4, 1 / 3, 0.0])


@pytest.mark.parametrize("index", [HotspotSwir(), Darkening()])
def test_indices_have_scene_shape(index):
    image = index(BandCube.from_scene(scenes(1, 0)[0], BANDS), pre_event())
    assert image.shape == (64, 64)
    assert np.isfinite(image).all()


def test_threshold_tuning_is_deterministic_and_separates_lava():
    train_scenes = scenes(3, 0)
    pre = pre_event()
    images = [Darkening()(BandCube.from_scene(s, BANDS), pre) for s in train_scenes]
    tuned = tune_threshold(images, train_scenes, 201)
    assert tuned.train_iou > 0.8
    assert tune_threshold(images, train_scenes, 201) == tuned


def test_band_stats_use_valid_pixels_only():
    scene = scenes(1, 0)[0]
    stats = band_stats([scene])
    reflectance = scene.bands[:, scene.valid].astype(np.float64) / 10_000
    np.testing.assert_allclose(stats.mean, reflectance.mean(axis=1), rtol=1e-4)


def test_patch_dataset_is_deterministic_and_skips_cloudy_patches():
    scene = scenes(1, 0)[0]
    prepared = prepare(scene, band_stats([scene]))
    first = PatchDataset([prepared], 16, 0.0, augment_seed=3)
    second = PatchDataset([prepared], 16, 0.0, augment_seed=3)
    assert len(first) == 16
    for a, b in zip(first[5], second[5], strict=True):
        assert torch.equal(a, b)
    cloudy = PreparedScene("d", prepared.image, prepared.label, np.zeros_like(prepared.valid))
    assert len(PatchDataset([cloudy], 16, 0.5, augment_seed=None)) == 0


def test_warmup_then_cosine_schedule():
    assert warmup_cosine_factor(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine_factor(9, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine_factor(100, 100, 10) == pytest.approx(0.0)
    values = [warmup_cosine_factor(s, 100, 10) for s in range(10, 100)]
    assert all(a >= b for a, b in pairwise(values))
