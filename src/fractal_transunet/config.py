"""Validated YAML configurations for data preparation, training and evaluation."""

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelName = Literal["unet", "transunet", "fractal"]
SEED_SUFFIX = re.compile(r"_seed\d+$")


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


def with_seed(config: TrainConfig, seed: int) -> TrainConfig:
    """Copy of `config` that trains with `seed` and writes to a directory named after it.

    The output directory's `_seed<k>` suffix is replaced by `_seed<seed>`, or
    appended when absent: `results/runs/unet_seed1` with seed 2 becomes
    `results/runs/unet_seed2`, so runs with different seeds never share a
    directory.
    """
    stem = SEED_SUFFIX.sub("", config.output_dir.name)
    output_dir = config.output_dir.with_name(f"{stem}_seed{seed}")
    return config.model_copy(update={"seed": seed, "output_dir": output_dir})


class BaselineConfig(FrozenModel):
    """Spectral-index baseline: which indices and how many threshold candidates."""

    data_config: Path
    indices: tuple[str, ...]
    quantile_levels: int = Field(default=1001, gt=1)
    output_dir: Path


class EvaluateConfig(FrozenModel):
    """Which prediction directories to score and how to compare them.

    `methods` maps a display name to the directory holding
    `predictions/<date>.npz`. `comparisons` lists `(a, b)` pairs for the paired
    tile bootstrap of `IoU(a) - IoU(b)` on the test dates.
    """

    data_config: Path
    methods: dict[str, Path]
    comparisons: tuple[tuple[str, str], ...]
    bootstrap_resamples: int = Field(default=2000, gt=0)
    seed: int = 0
    output_dir: Path
    figures_dir: Path


class SeedEvaluateConfig(FrozenModel):
    """Runs of each method across seeds, and which methods to compare.

    `runs` maps a method name to the directories of its runs, each holding
    `predictions/<date>.npz`; a deterministic method such as a threshold has
    one. `comparisons` lists `(a, b)` pairs for the seed-and-tile bootstrap of
    seed-mean pooled test IoU `a - b`.
    """

    data_config: Path
    runs: dict[str, tuple[Path, ...]]
    comparisons: tuple[tuple[str, str], ...]
    bootstrap_resamples: int = Field(default=2000, gt=0)
    seed: int = 0
    output_dir: Path
    figures_dir: Path

    @model_validator(mode="after")
    def _known_methods(self) -> "SeedEvaluateConfig":
        empty = [name for name, paths in self.runs.items() if not paths]
        if empty:
            raise ValueError(f"methods without runs: {empty}")
        unknown = {name for pair in self.comparisons for name in pair} - set(self.runs)
        if unknown:
            raise ValueError(f"comparisons name unknown methods: {sorted(unknown)}")
        return self


class ComplexityConfig(FrozenModel):
    """Training configs whose models are counted, and where the table goes."""

    train_configs: tuple[Path, ...]
    output_dir: Path


class DeployConfig(FrozenModel):
    """ONNX export, parity and latency settings.

    `sizes` are square input sides in pixels; `tolerance` is the largest
    allowed absolute logit difference between PyTorch and ONNX Runtime.
    """

    checkpoints: dict[str, Path]
    sizes: tuple[int, ...]
    tolerance: float = Field(gt=0)
    warmup_runs: int = Field(ge=0)
    timed_runs: int = Field(gt=0)
    seed: int = 0
    output_dir: Path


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


def read_config[ConfigT: BaseModel](path: Path, model: type[ConfigT]) -> ConfigT:
    """Read and validate a YAML file as `model`; raises like `load_data_config`."""
    return model.model_validate(_read_yaml(path))
