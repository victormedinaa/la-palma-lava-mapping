"""Synthetic shapes dataset for smoke runs and tests."""

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

BACKGROUND_NOISE_STD = 0.05
MIN_RADIUS_FRACTION = 0.15
MAX_RADIUS_FRACTION = 0.3
DISC_PROBABILITY = 0.5
SIGNAL_GAIN = 0.6
BACKGROUND_LEVEL = 0.2


class SyntheticShapes(Dataset[tuple[Tensor, Tensor]]):
    """Images with one bright disc or square on a noisy background.

    Every sample is a pure function of `(seed, index)`, so the dataset is
    deterministic and needs no files. Items are `(image, mask)` with image
    `(3, size, size)` float32 in `[0, 1]` and mask `(1, size, size)` float32
    in `{0, 1}`.
    """

    def __init__(self, length: int, size: int, seed: int) -> None:
        if length <= 0 or size <= 0:
            raise ValueError("length and size must be positive")
        self.length = length
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if not 0 <= index < self.length:
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        size = self.size
        radius = size * rng.uniform(MIN_RADIUS_FRACTION, MAX_RADIUS_FRACTION)
        cx, cy = rng.uniform(radius, size - radius, size=2)
        ys, xs = np.mgrid[0:size, 0:size]
        if rng.random() < DISC_PROBABILITY:
            mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius**2
        else:
            mask = (np.abs(xs - cx) <= radius) & (np.abs(ys - cy) <= radius)
        tint = rng.uniform(0.5, 1.0, size=3)
        image = BACKGROUND_NOISE_STD * rng.standard_normal((3, size, size)) + BACKGROUND_LEVEL
        image = image + mask[None] * tint[:, None, None] * SIGNAL_GAIN
        return (
            torch.from_numpy(np.clip(image, 0.0, 1.0)).float(),
            torch.from_numpy(mask[None].astype(np.float32)),
        )
