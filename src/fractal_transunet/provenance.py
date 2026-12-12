"""Run provenance written next to every set of outputs."""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from pydantic import BaseModel

TRACKED_PACKAGES = ("torch", "numpy", "rasterio", "onnxruntime", "pydantic")


def git_sha() -> str:
    """Return the current commit SHA, or `unknown` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def provenance(seed: int | None) -> dict[str, object]:
    """Git SHA, seed, Python and package versions, and device facts."""
    return {
        "git_sha": git_sha(),
        "seed": seed,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in TRACKED_PACKAGES},
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


def write_run_record(config: BaseModel, output_dir: Path, seed: int | None) -> None:
    """Write the resolved `config.yaml` and `provenance.json` into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = json.loads(config.model_dump_json())
    (output_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    (output_dir / "provenance.json").write_text(json.dumps(provenance(seed), indent=2) + "\n")
