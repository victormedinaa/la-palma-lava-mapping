"""Spectral indices for lava and the threshold tuned on training dates.

Two indices, both computed from L2A reflectance:

* `nhi_swir`: `(B12 - B11) / (B12 + B11)`, the SWIR normalised hotspot index
  form; it responds to lava hot enough to emit at 2.2 um and misses cooled flows.
* `darkening`: `(pre - post) / (pre + post)` on the mean of B08, B11 and B12
  against the pre-event scene; fresh lava is darker than the vegetation,
  soil and buildings it covers, hot or not.

A pixel is lava when the index exceeds the threshold.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from fractal_transunet.data.scenes import SceneArrays, to_reflectance
from fractal_transunet.metrics import Counts, iou

EPSILON = 1e-6
DARKENING_BANDS = ("B08", "B11", "B12")


@dataclass(frozen=True)
class BandCube:
    """Reflectance `(C, H, W)` with band names."""

    reflectance: NDArray[np.float32]
    bands: tuple[str, ...]

    def band(self, name: str) -> NDArray[np.float32]:
        """One band `(H, W)`; raises KeyError if the cube lacks it."""
        if name not in self.bands:
            raise KeyError(f"band {name} not in {self.bands}")
        band: NDArray[np.float32] = self.reflectance[self.bands.index(name)]
        return band

    @classmethod
    def from_scene(cls, scene: SceneArrays, bands: Sequence[str]) -> "BandCube":
        return cls(to_reflectance(scene.bands, scene.processing_baseline), tuple(bands))


class SpectralIndex(Protocol):
    """An index image `(H, W)` from the post-event and pre-event cubes."""

    @property
    def name(self) -> str: ...

    def __call__(self, post: BandCube, pre: BandCube) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class HotspotSwir:
    """`(B12 - B11) / (B12 + B11)`; ignores the pre-event scene."""

    name: str = "nhi_swir"

    def __call__(self, post: BandCube, pre: BandCube) -> NDArray[np.float32]:
        b11, b12 = post.band("B11"), post.band("B12")
        index: NDArray[np.float32] = ((b12 - b11) / (b12 + b11 + EPSILON)).astype(np.float32)
        return index


@dataclass(frozen=True)
class Darkening:
    """Normalised drop of mean NIR and SWIR reflectance from the pre-event scene."""

    name: str = "darkening"

    def __call__(self, post: BandCube, pre: BandCube) -> NDArray[np.float32]:
        after = np.mean([post.band(b) for b in DARKENING_BANDS], axis=0)
        before = np.mean([pre.band(b) for b in DARKENING_BANDS], axis=0)
        index: NDArray[np.float32] = ((before - after) / (before + after + EPSILON)).astype(
            np.float32
        )
        return index


INDICES: dict[str, SpectralIndex] = {index.name: index for index in (HotspotSwir(), Darkening())}


@dataclass(frozen=True)
class TunedThreshold:
    """Threshold maximising pooled IoU on the training dates, and that IoU."""

    threshold: float
    train_iou: float


def sweep(
    lava_values: NDArray[np.float32],
    background_values: NDArray[np.float32],
    thresholds: NDArray[np.float32],
) -> NDArray[np.float64]:
    """Pooled IoU of the rule `index > t` for every threshold `t`.

    `lava_values` and `background_values` are index values at valid reference
    lava and non-lava pixels.
    """
    lava = np.sort(lava_values)
    background = np.sort(background_values)
    tp = len(lava) - np.searchsorted(lava, thresholds, side="right")
    fp = len(background) - np.searchsorted(background, thresholds, side="right")
    fn = len(lava) - tp
    return np.array(
        [iou(Counts(int(a), int(b), int(c))) for a, b, c in zip(tp, fp, fn, strict=True)]
    )


def tune_threshold(
    index_images: Sequence[NDArray[np.float32]],
    scenes: Sequence[SceneArrays],
    levels: int,
) -> TunedThreshold:
    """Pick the threshold with the best pooled IoU over `scenes`.

    Candidates are `levels` quantiles of the valid index values. Only the
    scenes passed in are read, so callers pass training dates only.
    """
    lava = [img[s.valid & (s.label > 0)] for img, s in zip(index_images, scenes, strict=True)]
    rest = [img[s.valid & (s.label == 0)] for img, s in zip(index_images, scenes, strict=True)]
    lava_values, background_values = np.concatenate(lava), np.concatenate(rest)
    pooled = np.concatenate([lava_values, background_values])
    thresholds = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, levels))).astype(np.float32)
    scores = sweep(lava_values, background_values, thresholds)
    best = int(np.argmax(scores))
    return TunedThreshold(threshold=float(thresholds[best]), train_iou=float(scores[best]))
