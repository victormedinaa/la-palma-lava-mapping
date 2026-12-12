import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fractal_transunet.evaluate import paired_bootstrap, pooled_iou_from_tiles
from fractal_transunet.losses import masked_dice_bce
from fractal_transunet.metrics import Counts, area_error_ha, confusion, f1, iou, tile_counts


def masks():
    predicted = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=bool)
    reference = np.array([[1, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    valid = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=bool)
    return predicted, reference, valid


def test_hand_computed_iou_f1_and_area():
    counts = confusion(*masks())
    assert counts == Counts(tp=2, fp=1, fn=2)
    assert iou(counts) == pytest.approx(2 / 5)
    assert f1(counts) == pytest.approx(4 / 7)
    assert area_error_ha(counts) == pytest.approx((3 - 4) * 0.01)


def test_invalid_pixels_are_ignored():
    predicted, reference, valid = masks()
    predicted[0, 3] = True
    assert confusion(predicted, reference, valid) == Counts(2, 1, 2)


def test_empty_masks_score_one():
    assert iou(Counts(0, 0, 0)) == 1.0
    assert f1(Counts(0, 0, 0)) == 1.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shapes differ"):
        confusion(np.zeros((2, 2), bool), np.zeros((2, 3), bool), np.zeros((2, 2), bool))


@settings(max_examples=50, deadline=None)
@given(arrays(bool, (8, 8)), arrays(bool, (8, 8)), arrays(bool, (8, 8)))
def test_tile_counts_sum_to_whole_image_counts(predicted, reference, valid):
    tiles = tile_counts(predicted, reference, valid, 4)
    whole = confusion(predicted, reference, valid)
    assert tiles.shape == (4, 3)
    assert tuple(tiles.sum(axis=0)) == (whole.tp, whole.fp, whole.fn)
    assert 0.0 <= iou(whole) <= f1(whole) <= 1.0


def test_bootstrap_of_identical_methods_is_zero():
    rng = np.random.default_rng(0)
    tiles = [rng.integers(0, 50, size=(10, 3)) for _ in range(2)]
    observed, low, high = paired_bootstrap(tiles, tiles, 200, np.random.default_rng(1))
    assert observed == low == high == 0.0


def test_bootstrap_interval_contains_observed_difference():
    rng = np.random.default_rng(0)
    better = [rng.integers(20, 50, size=(30, 3)) * np.array([2, 1, 1]) for _ in range(3)]
    worse = [rng.integers(20, 50, size=(30, 3)) for _ in range(3)]
    observed, low, high = paired_bootstrap(better, worse, 500, np.random.default_rng(1))
    expected = pooled_iou_from_tiles(np.concatenate(better)) - pooled_iou_from_tiles(
        np.concatenate(worse)
    )
    assert low <= observed <= high
    assert observed == pytest.approx(expected)
    assert low > 0


def test_masked_loss_ignores_invalid_pixels_and_rejects_empty_masks():
    logits = torch.zeros(1, 1, 2, 2)
    target = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    changed = logits.clone()
    changed[..., 1, :] = 50.0
    expected = masked_dice_bce(changed, target, valid).item()
    assert masked_dice_bce(logits, target, valid).item() == pytest.approx(expected)
    with pytest.raises(ValueError, match="no valid pixel"):
        masked_dice_bce(logits, target, torch.zeros_like(valid))


@settings(max_examples=30, deadline=None)
@given(st.floats(-30, 30))
def test_masked_loss_is_finite_for_extreme_logits(value):
    logits = torch.full((1, 1, 4, 4), value)
    target = torch.zeros(1, 1, 4, 4)
    target[..., :2, :] = 1
    assert torch.isfinite(masked_dice_bce(logits, target, torch.ones_like(target)))
