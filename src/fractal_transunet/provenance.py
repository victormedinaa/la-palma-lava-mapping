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


def _git(*args: str, cwd: Path | None) -> str | None:
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=cwd)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout


def git_sha(cwd: Path | None = None) -> str:
    """Return the current commit SHA, or `unknown` outside a git checkout."""
    output = _git("rev-parse", "HEAD", cwd=cwd)
    return "unknown" if output is None else output.strip()


def tracked_tree_clean(cwd: Path | None = None) -> bool | None:
    """Whether every tracked file matches HEAD; `None` outside a git checkout.

    Untracked files are ignored on purpose: run outputs sit untracked in the
    working tree until they are committed, and they do not change the code
    that produced them.
    """
    output = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    return None if output is None else output.strip() == ""


def provenance(seed: int | None) -> dict[str, object]:
    """Git SHA and tracked-tree state, seed, Python and package versions, device facts."""
    return {
        "git_sha": git_sha(),
        "git_tracked_clean": tracked_tree_clean(),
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
