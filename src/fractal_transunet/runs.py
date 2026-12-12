"""Shared helpers to load the scenes of a split and seed a run."""

import random
from collections.abc import Sequence

import numpy as np
import torch

from fractal_transunet.config import DataConfig
from fractal_transunet.data.manifest import DataManifest, scene_path
from fractal_transunet.data.scenes import SceneArrays, load_scene


def load_dates(config: DataConfig, dates: Sequence[str]) -> list[SceneArrays]:
    """Load the processed scenes of `dates` in order."""
    return [load_scene(scene_path(config.processed_dir, date)) for date in dates]


def paired_dates(manifest: DataManifest) -> list[str]:
    """All paired dates, oldest first."""
    return sorted(pair.date for pair in manifest.pairs)


def split_of(manifest: DataManifest, date: str) -> str:
    """Name of the split holding `date`."""
    for name in ("train", "val", "test"):
        if date in getattr(manifest.split, name):
            return name
    raise KeyError(date)


def seed_everything(seed: int) -> None:
    """Seed `random` and PyTorch and ask cuDNN for deterministic kernels.

    NumPy randomness in this package goes through explicit seeded generators.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def numpy_generator(seed: int) -> np.random.Generator:
    """A NumPy generator for the given seed."""
    return np.random.default_rng(seed)
