"""Patch-wise inference over a whole scene and on-disk prediction masks."""

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from fractal_transunet.data.split import patch_origins

DECISION_THRESHOLD = 0.5


@torch.no_grad()
def predict_probabilities(
    model: nn.Module, image: NDArray[np.float32], patch_size: int, batch_size: int
) -> NDArray[np.float32]:
    """Lava probability `(H, W)` for a standardised `(C, H, W)` image.

    The image is cut into the same non-overlapping patches the model was
    trained on, so every pixel is predicted once with the training context.
    """
    model.eval()
    device = next(model.parameters()).device
    _, height, width = image.shape
    origins = patch_origins(height, width, patch_size)
    output = np.zeros((height, width), dtype=np.float32)
    for start in range(0, len(origins), batch_size):
        chunk = origins[start : start + batch_size]
        batch = np.stack([image[:, r : r + patch_size, c : c + patch_size] for r, c in chunk])
        probabilities = torch.sigmoid(model(torch.from_numpy(batch).to(device))).cpu().numpy()
        for (row, col), patch in zip(chunk, probabilities[:, 0], strict=True):
            output[row : row + patch_size, col : col + patch_size] = patch
    return output


def save_prediction(mask: NDArray[np.bool_], directory: Path, date: str) -> None:
    """Write a boolean lava mask as `<directory>/<date>.npz`."""
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{date}.npz", mask=mask.astype(np.uint8))


def load_prediction(directory: Path, date: str) -> NDArray[np.bool_]:
    """Read a mask written by `save_prediction`.

    Raises
    ------
    FileNotFoundError
        If the method has no prediction for `date`.
    """
    path = directory / f"{date}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"prediction not found: {path}")
    with np.load(path) as archive:
        mask: NDArray[np.bool_] = archive["mask"].astype(bool)
    return mask
