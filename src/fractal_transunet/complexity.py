"""Parameter and FLOP counts of the configured models at the training patch size."""

import csv
import logging

import torch
from torch.utils.flop_counter import FlopCounterMode

from fractal_transunet.config import ComplexityConfig, load_data_config, load_train_config
from fractal_transunet.data.manifest import load_manifest
from fractal_transunet.models.registry import build_model, parameter_count

LOGGER = logging.getLogger(__name__)


def count_flops(model: torch.nn.Module, shape: tuple[int, int, int, int]) -> tuple[int, list[str]]:
    """Forward FLOPs in eval mode and the ops FlopCounterMode had no formula for.

    FlopCounterMode counts a multiply-add as 2 FLOPs; batch norm, activations,
    pooling, softmax and layer norm have no formula and count zero.
    """
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(shape))
    unsupported = sorted(str(op) for op in counter.get_unsupported_ops())
    return int(counter.get_total_flops()), unsupported


def run_complexity(config: ComplexityConfig) -> list[dict[str, object]]:
    """Write `complexity.csv` with parameters, GFLOPs per patch and unsupported ops."""
    rows: list[dict[str, object]] = []
    for path in config.train_configs:
        train_config = load_train_config(path)
        data = load_data_config(train_config.data_config)
        bands = len(load_manifest(data.manifest_path).bands)
        model = build_model(train_config.model, bands)
        flops, unsupported = count_flops(model, (1, bands, data.patch_size, data.patch_size))
        rows.append(
            {
                "model": train_config.model.name,
                "base_width": train_config.model.base_width,
                "parameters": parameter_count(model),
                "patch_size": data.patch_size,
                "gflops_per_patch": round(flops / 1e9, 4),
                "unsupported_ops": " ".join(unsupported),
            }
        )
        LOGGER.info("%s", rows[-1])
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / "complexity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
