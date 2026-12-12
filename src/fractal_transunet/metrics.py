"""Pixel metrics against the EMS reference on valid pixels: IoU, F1 and area error."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fractal_transunet.data.grid import HECTARES_PER_PIXEL


@dataclass(frozen=True)
class Counts:
    """Confusion counts over valid pixels; `tp + fn` is the reference lava area in pixels."""

    tp: int
    fp: int
    fn: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)


def confusion(
    predicted: NDArray[np.bool_], reference: NDArray[np.bool_], valid: NDArray[np.bool_]
) -> Counts:
    """Counts over pixels where `valid` is true. All arrays share one shape."""
    if not predicted.shape == reference.shape == valid.shape:
        raise ValueError(f"shapes differ: {predicted.shape}, {reference.shape}, {valid.shape}")
    pred = predicted & valid
    ref = reference & valid
    return Counts(
        tp=int(np.count_nonzero(pred & ref)),
        fp=int(np.count_nonzero(pred & ~ref)),
        fn=int(np.count_nonzero(~pred & ref)),
    )


def iou(counts: Counts) -> float:
    """Intersection over union `tp / (tp + fp + fn)`; 1 when both masks are empty."""
    union = counts.tp + counts.fp + counts.fn
    return 1.0 if union == 0 else counts.tp / union


def f1(counts: Counts) -> float:
    """F1 (Dice) `2 tp / (2 tp + fp + fn)`; 1 when both masks are empty."""
    denominator = 2 * counts.tp + counts.fp + counts.fn
    return 1.0 if denominator == 0 else 2 * counts.tp / denominator


def area_error_ha(counts: Counts) -> float:
    """Predicted minus reference lava area in hectares (10 m pixel = 0.01 ha)."""
    predicted = counts.tp + counts.fp
    reference = counts.tp + counts.fn
    return (predicted - reference) * HECTARES_PER_PIXEL


def tile_counts(
    predicted: NDArray[np.bool_],
    reference: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    tile: int,
) -> NDArray[np.int64]:
    """Per-tile `(tp, fp, fn)` on a `tile`-pixel grid, shape `(n_tiles, 3)`, row-major order.

    Raises
    ------
    ValueError
        If the image is not a whole number of tiles.
    """
    height, width = predicted.shape
    if height % tile or width % tile:
        raise ValueError(f"{height}x{width} is not a multiple of tile {tile}")

    def blocks(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        reshaped = mask.reshape(height // tile, tile, width // tile, tile).swapaxes(1, 2)
        return reshaped.reshape(-1, tile * tile)

    pred = blocks(predicted & valid)
    ref = blocks(reference & valid)
    return np.stack(
        [(pred & ref).sum(1), (pred & ~ref).sum(1), (~pred & ref).sum(1)], axis=1
    ).astype(np.int64)
