"""Normalised scenes in memory and the training patch dataset."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from fractal_transunet.data.scenes import SceneArrays, to_reflectance
from fractal_transunet.data.split import patch_origins

MIN_STD = 1e-6
ROTATIONS = 4


@dataclass(frozen=True)
class BandStats:
    """Per-band mean and standard deviation of reflectance over valid training pixels."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def normalise(self, reflectance: NDArray[np.float32]) -> NDArray[np.float32]:
        """Standardise a `(C, H, W)` reflectance array band by band."""
        mean = np.asarray(self.mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.std, dtype=np.float32)[:, None, None]
        out: NDArray[np.float32] = ((reflectance - mean) / std).astype(np.float32)
        return out


def band_stats(scenes: Sequence[SceneArrays]) -> BandStats:
    """Mean and std of each band over the valid pixels of `scenes` (training dates only)."""
    pixels = np.concatenate(
        [to_reflectance(s.bands, s.processing_baseline)[:, s.valid] for s in scenes], axis=1
    )
    return BandStats(
        mean=tuple(float(v) for v in pixels.mean(axis=1)),
        std=tuple(float(max(v, MIN_STD)) for v in pixels.std(axis=1)),
    )


@dataclass(frozen=True)
class PreparedScene:
    """Model-ready arrays: `image (C, H, W)` float32, `label` and `valid` `(H, W)` uint8."""

    date: str
    image: NDArray[np.float32]
    label: NDArray[np.uint8]
    valid: NDArray[np.uint8]


def prepare(scene: SceneArrays, stats: BandStats) -> PreparedScene:
    """Convert digital numbers to standardised reflectance."""
    image = stats.normalise(to_reflectance(scene.bands, scene.processing_baseline))
    return PreparedScene(scene.date, image, scene.label, scene.valid.astype(np.uint8))


class PatchDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Square patches of prepared scenes with optional flips and 90-degree rotations.

    Patches whose valid fraction is below `min_valid_fraction` are skipped.
    Augmentation for item `i` in epoch `e` is drawn from a generator seeded by
    `(seed, e, i)`, so a run is reproducible; call `set_epoch` before each
    epoch. Items are `(image (C, P, P), label (1, P, P), valid (1, P, P))`.
    """

    def __init__(
        self,
        scenes: Sequence[PreparedScene],
        patch_size: int,
        min_valid_fraction: float,
        augment_seed: int | None,
    ) -> None:
        self.scenes = list(scenes)
        self.patch_size = patch_size
        self.augment_seed = augment_seed
        self.epoch = 0
        self.index: list[tuple[int, int, int]] = []
        for scene_index, scene in enumerate(self.scenes):
            height, width = scene.label.shape
            for row, col in patch_origins(height, width, patch_size):
                window = scene.valid[row : row + patch_size, col : col + patch_size]
                if window.mean() >= min_valid_fraction:
                    self.index.append((scene_index, row, col))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor, Tensor]:
        scene_index, row, col = self.index[item]
        scene = self.scenes[scene_index]
        window = (slice(row, row + self.patch_size), slice(col, col + self.patch_size))
        arrays: tuple[NDArray[np.generic], ...] = (
            scene.image[(slice(None), *window)],
            scene.label[window][None],
            scene.valid[window][None],
        )
        if self.augment_seed is not None:
            rng = np.random.default_rng([self.augment_seed, self.epoch, item])
            arrays = _augment(arrays, rng)
        image, label, valid = (
            torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)) for array in arrays
        )
        return image, label, valid


def _augment(
    arrays: tuple[NDArray[np.generic], ...], rng: np.random.Generator
) -> tuple[NDArray[np.generic], ...]:
    turns = int(rng.integers(ROTATIONS))
    rotated = tuple(np.rot90(array, k=turns, axes=(-2, -1)) for array in arrays)
    if rng.integers(2):
        return tuple(np.flip(array, axis=-1) for array in rotated)
    return rotated
