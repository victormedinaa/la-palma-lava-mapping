"""Masked Dice plus binary cross-entropy on logits."""

import torch
from torch import Tensor
from torch.nn import functional

EPSILON = 1.0


def masked_dice_bce(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """`(1 - soft Dice) + BCE`, both over pixels where `valid` is 1.

    The soft Dice is computed over the whole batch with an additive smoothing
    of one pixel, so patches without lava do not produce 0/0. All inputs are
    `(B, 1, H, W)`; `target` and `valid` hold 0 or 1.

    Raises
    ------
    ValueError
        If no pixel in the batch is valid.
    """
    weight = valid.float()
    count = weight.sum()
    if count == 0:
        raise ValueError("batch has no valid pixel")
    bce = functional.binary_cross_entropy_with_logits(
        logits, target, weight=weight, reduction="sum"
    )
    probabilities = torch.sigmoid(logits) * weight
    intersection = (probabilities * target).sum()
    dice = (2 * intersection + EPSILON) / (probabilities.sum() + (target * weight).sum() + EPSILON)
    return bce / count + (1 - dice)
