"""Segmentation losses and the Dice metric on logits."""

import torch
from torch import Tensor
from torch.nn import functional

EPSILON = 1e-6


def soft_dice(logits: Tensor, target: Tensor) -> Tensor:
    """Per-image soft Dice coefficient.

    Parameters
    ----------
    logits
        Raw model output `(B, 1, H, W)`.
    target
        Binary mask `(B, 1, H, W)`.

    Returns
    -------
    Tensor
        Dice per image, shape `(B,)`. Two empty masks score 1.
    """
    probs = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    intersection = (probs * target).sum(dim=1)
    total = probs.sum(dim=1) + target.sum(dim=1)
    return (2 * intersection + EPSILON) / (total + EPSILON)


def dice_bce_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Sum of `1 - soft Dice` and binary cross-entropy, both on logits."""
    bce = functional.binary_cross_entropy_with_logits(logits, target)
    return bce + (1.0 - soft_dice(logits, target)).mean()
