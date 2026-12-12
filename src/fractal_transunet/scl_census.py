"""How Sen2Cor's scene classification (SCL) labels the EMS lava extent on one paired date.

This is the evidence behind the cloud screen in `data.screening`: if a class
covers a large share of the lava and a small share of everything else,
masking that class removes the flow rather than cloud.
"""

import csv
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import numpy as np
from numpy.typing import NDArray

from fractal_transunet.config import DataConfig
from fractal_transunet.data.attribution import write_attribution
from fractal_transunet.data.grid import Grid
from fractal_transunet.data.manifest import DataManifest, SceneRecord, load_manifest, scene_path
from fractal_transunet.data.pipeline import SCL_ASSET
from fractal_transunet.data.scenes import load_scene, read_on_grid
from fractal_transunet.data.stac import fetch_token, sign
from fractal_transunet.provenance import provenance

SCL_CLASS_NAMES = (
    "no data",
    "saturated or defective",
    "dark area pixels",
    "cloud shadows",
    "vegetation",
    "not vegetated",
    "water",
    "unclassified",
    "cloud medium probability",
    "cloud high probability",
    "thin cirrus",
    "snow",
)
SclReader = Callable[[SceneRecord, Grid], NDArray[np.uint8]]


@dataclass(frozen=True)
class ClassShare:
    """Pixels of one SCL class inside and outside the EMS lava extent.

    `lava_fraction` is the class's share of all lava pixels and
    `other_fraction` its share of all non-lava pixels of the grid.
    """

    scl_class: int
    name: str
    lava_pixels: int
    lava_fraction: float
    other_pixels: int
    other_fraction: float


def class_shares(scl: NDArray[np.uint8], lava: NDArray[np.bool_]) -> list[ClassShare]:
    """Share of every SCL class (0 to 11) among lava and among non-lava pixels.

    Both arrays are `(H, W)` on the same grid. A share is 0 when its
    denominator is empty.

    Raises
    ------
    ValueError
        If the shapes differ or `scl` holds a value outside 0 to 11.
    """
    if scl.shape != lava.shape:
        raise ValueError(f"SCL shape {scl.shape} differs from label shape {lava.shape}")
    if scl.size and int(scl.max()) >= len(SCL_CLASS_NAMES):
        raise ValueError(f"SCL value {int(scl.max())} is not a Sen2Cor class")
    classes = len(SCL_CLASS_NAMES)
    inside = np.bincount(scl[lava], minlength=classes)
    outside = np.bincount(scl[~lava], minlength=classes)
    lava_total, other_total = max(int(inside.sum()), 1), max(int(outside.sum()), 1)
    return [
        ClassShare(
            scl_class=code,
            name=name,
            lava_pixels=int(inside[code]),
            lava_fraction=round(int(inside[code]) / lava_total, 4),
            other_pixels=int(outside[code]),
            other_fraction=round(int(outside[code]) / other_total, 4),
        )
        for code, name in enumerate(SCL_CLASS_NAMES)
    ]


def census(
    manifest: DataManifest, processed_dir: Path, date: str, read_scl: SclReader
) -> list[ClassShare]:
    """SCL class shares on the paired scene of `date`, against its rasterised EMS label.

    Raises
    ------
    KeyError
        If `date` is not a paired date of the manifest.
    """
    pair = next((p for p in manifest.pairs if p.date == date), None)
    if pair is None:
        raise KeyError(f"{date} is not a paired date; choose one of the manifest pairs")
    scene = load_scene(scene_path(processed_dir, date))
    scl = read_scl(manifest.scene(pair.scene_id), manifest.grid.to_grid())
    return class_shares(scl, scene.label > 0)


def planetary_computer_reader(client: httpx.Client, token_url: str) -> SclReader:
    """Reader that signs the scene's SCL href and reads only the grid window."""
    token = fetch_token(client, token_url)

    def read(record: SceneRecord, grid: Grid) -> NDArray[np.uint8]:
        return read_on_grid(sign(record.hrefs[SCL_ASSET], token), grid).astype(np.uint8)

    return read


def write_census(shares: list[ClassShare], path: Path) -> None:
    """Write one CSV row per SCL class."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(shares[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(share) for share in shares)


def run_census(config: DataConfig, date: str, output_dir: Path, read_scl: SclReader) -> Path:
    """Compute the census for `date` and write `<date>.csv`, provenance and attribution."""
    manifest = load_manifest(config.manifest_path)
    shares = census(manifest, config.processed_dir, date, read_scl)
    path = output_dir / f"scl_in_lava_{date}.csv"
    write_census(shares, path)
    (output_dir / "provenance.json").write_text(json.dumps(provenance(None), indent=2) + "\n")
    write_attribution(manifest, output_dir)
    return path
