"""Chronological date split and the patch grid."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DateSplit:
    """Dates (ISO `YYYY-MM-DD`) in each split; train dates precede validation, then test."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]


def split_by_date(dates: Sequence[str], val_dates: int, test_dates: int) -> DateSplit:
    """Assign the latest `test_dates` dates to test, the `val_dates` before them to validation.

    Raises
    ------
    ValueError
        If dates repeat or fewer than one training date would remain.
    """
    ordered = sorted(dates)
    if len(set(ordered)) != len(ordered):
        raise ValueError("dates must be unique")
    train_count = len(ordered) - val_dates - test_dates
    if train_count < 1 or val_dates < 1 or test_dates < 1:
        raise ValueError(
            f"cannot split {len(ordered)} dates into {val_dates} val, {test_dates} test"
        )
    return DateSplit(
        train=tuple(ordered[:train_count]),
        val=tuple(ordered[train_count : train_count + val_dates]),
        test=tuple(ordered[train_count + val_dates :]),
    )


def patch_origins(height: int, width: int, patch_size: int) -> list[tuple[int, int]]:
    """Top-left `(row, col)` of the non-overlapping patches tiling a `height x width` image.

    Raises
    ------
    ValueError
        If the image is not a whole number of patches.
    """
    if height % patch_size or width % patch_size:
        raise ValueError(f"{height}x{width} is not a multiple of patch size {patch_size}")
    return [
        (row, col) for row in range(0, height, patch_size) for col in range(0, width, patch_size)
    ]
