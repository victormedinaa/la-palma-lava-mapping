"""Validated run configuration."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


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


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML config.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    pydantic.ValidationError
        If a field is missing, unknown or out of range.
    """
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    return RunConfig.model_validate(yaml.safe_load(path.read_text()))
