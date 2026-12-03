"""Run provenance written next to every set of outputs."""

import json
import platform
import subprocess
from importlib.metadata import version

import torch
import yaml

from fractal_transunet.config import RunConfig

TRACKED_PACKAGES = ("torch", "numpy", "pydantic", "pyyaml")


def git_sha() -> str:
    """Return the current commit SHA, or `unknown` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def write_manifest(config: RunConfig) -> None:
    """Write `config.yaml` and `manifest.json` into `config.output_dir`."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    resolved = json.loads(config.model_dump_json())
    (config.output_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    manifest = {
        "git_sha": git_sha(),
        "seed": config.seed,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in TRACKED_PACKAGES},
        "cuda_available": torch.cuda.is_available(),
    }
    (config.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
