"""Validated YAML configurations for data preparation, training and evaluation."""

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ModelName = Literal["unet", "transunet", "fractal"]


class FrozenModel(BaseModel):
    """Immutable pydantic model that rejects unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class StacConfig(FrozenModel):
    """Where and how Sentinel-2 L2A scenes are searched."""

    search_url: str
    token_url: str
    collection: str
    mgrs_tile: str
    crs: str
    start: date
    end: date
    processing_baseline: str


class EmsConfig(FrozenModel):
    """Which EMS products and which layer and class hold the lava extent."""

    products_csv: Path
    lava_layer: str
    lava_class: str


class SplitConfig(FrozenModel):
    """Number of latest dates held out for validation and test."""

    val_dates: int = Field(gt=0)
    test_dates: int = Field(gt=0)


class DataConfig(FrozenModel):
    """Data preparation: search, screening, pairing, grid and storage paths."""

    stac: StacConfig
    ems: EmsConfig
    split: SplitConfig
    aoi_lonlat: tuple[float, float, float, float]
    eruption_onset: date
    bands: tuple[str, ...]
    max_invalid_fraction: float = Field(ge=0, le=1)
    max_label_gap_days: float = Field(ge=0)
    patch_size: int = Field(gt=0)
    raw_dir: Path
    processed_dir: Path
    manifest_path: Path


class ModelConfig(FrozenModel):
    """Architecture choice and its size knobs.

    `base_width` is the channel count of the first encoder stage; the next
    stages use 2x and 4x and the bottleneck 8x. `fractal_depth` and the
    drop-path rates apply to the fractal model only; `vit_layers` and
    `vit_heads` to the two models with a transformer bottleneck.
    """

    name: ModelName
    base_width: int = Field(gt=0)
    vit_layers: int = Field(default=2, ge=0)
    vit_heads: int = Field(default=4, gt=0)
    mlp_ratio: int = Field(default=2, gt=0)
    fractal_depth: int = Field(default=3, gt=0)
    drop_path_local: float = Field(default=0.15, ge=0, lt=1)
    drop_path_global: float = Field(default=0.5, ge=0, le=1)


class TrainConfig(FrozenModel):
    """One training run."""

    seed: int = 0
    data_config: Path
    model: ModelConfig
    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_fraction: float = Field(default=0.05, ge=0, lt=1)
    patience: int = Field(gt=0)
    max_train_patches: int | None = Field(default=None, gt=0)
    output_dir: Path


class RunConfig(BaseModel):
    """Configuration of one training run, loaded from YAML."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0
    image_size: int = Field(default=64, gt=0)
    train_images: int = Field(default=64, gt=0)
    val_images: int = Field(default=16, gt=0)
    base_filters: int = Field(default=8, gt=0)
    batch_size: int = Field(default=8, gt=0)
    epochs: int = Field(default=3, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    output_dir: Path = Path("results/smoke")


def _read_yaml(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    return yaml.safe_load(path.read_text())


def load_data_config(path: Path) -> DataConfig:
    """Read and validate a data config.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    pydantic.ValidationError
        If a field is missing, unknown or out of range.
    """
    return DataConfig.model_validate(_read_yaml(path))


def load_train_config(path: Path) -> TrainConfig:
    """Read and validate a training config; raises like `load_data_config`."""
    return TrainConfig.model_validate(_read_yaml(path))


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML config.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    pydantic.ValidationError
        If a field is missing, unknown or out of range.
    """
    return RunConfig.model_validate(_read_yaml(path))
