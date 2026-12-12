"""Pairing of Sentinel-2 acquisitions with the EMS delineation closest in time."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class Pair:
    """A scene and the label closest to it; `gap_days` is label time minus scene time."""

    scene_id: str
    label_id: str
    gap_days: float


def pair_closest(
    scenes: Sequence[tuple[str, datetime]],
    labels: Sequence[tuple[str, datetime]],
    max_gap_days: float,
) -> list[Pair]:
    """Pair each scene with the label nearest in time, dropping pairs above `max_gap_days`.

    Ties go to the earlier label, which cannot contain lava emplaced after the scene.

    Raises
    ------
    ValueError
        If `labels` is empty or `max_gap_days` is negative.
    """
    if not labels:
        raise ValueError("no labels to pair with")
    if max_gap_days < 0:
        raise ValueError("max_gap_days must be non-negative")
    pairs: list[Pair] = []
    for scene_id, scene_time in scenes:
        label_id, label_time = min(
            labels, key=lambda label: (abs((label[1] - scene_time).total_seconds()), label[1])
        )
        gap = (label_time - scene_time).total_seconds() / SECONDS_PER_DAY
        if abs(gap) <= max_gap_days:
            pairs.append(Pair(scene_id, label_id, round(gap, 3)))
    return pairs
