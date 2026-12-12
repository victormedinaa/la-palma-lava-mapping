"""Copernicus EMS Rapid Mapping products of activation EMSR546 (La Palma, 2021).

Each grading or monitoring product is a zip of shapefiles and GeoJSON. The lava
extent is the `observedEventA` layer, features with `obj_desc == "Lava flow"`,
in EPSG:4326. The `source` table lists the images used; lava features point to
it through `dmg_src_id`. The label time of a product is the latest acquisition
among the images its lava features were drawn from.
"""

import csv
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from fractal_transunet.data.dbf import read_dbf

DOWNLOAD_CHUNK_BYTES = 1 << 20


class EmsPackageError(ValueError):
    """Raised when a vector package lacks the expected layers or fields."""


class ChecksumMismatchError(ValueError):
    """Raised when a downloaded file does not match its recorded SHA-256."""


@dataclass(frozen=True)
class EmsProduct:
    """One EMS product: identifier such as `MONIT30` and its vector package URL."""

    product_id: str
    url: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class ImageSource:
    """One row of a product's `source` table."""

    source_id: str
    name: str
    acquired: datetime | None
    resolution: str
    phase: str


@dataclass(frozen=True)
class LavaLayer:
    """Lava-flow polygons of one product and the images they were drawn from."""

    geometries: tuple[dict[str, Any], ...]
    sources: tuple[ImageSource, ...]
    reported_area_ha: float

    @property
    def label_time(self) -> datetime:
        """Latest acquisition among the source images of the lava features."""
        times = [source.acquired for source in self.sources if source.acquired is not None]
        if not times:
            raise EmsPackageError("lava features reference no dated source image")
        return max(times)


def read_products_csv(path: Path) -> list[EmsProduct]:
    """Read the committed product list (`product_id,url`)."""
    if not path.is_file():
        raise FileNotFoundError(f"EMS product list not found: {path}")
    with path.open(newline="") as handle:
        return [EmsProduct(row["product_id"], row["url"]) for row in csv.DictReader(handle)]


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(client: httpx.Client, url: str, destination: Path, expected_sha256: str | None) -> str:
    """Download `url` to `destination` unless a file with the expected hash is already there.

    Returns the SHA-256 of the file on disk.

    Raises
    ------
    httpx.HTTPStatusError
        On a non-2xx response.
    ChecksumMismatchError
        If `expected_sha256` is given and the downloaded file differs.
    """
    cached = expected_sha256 is not None and destination.is_file()
    if cached and sha256_file(destination) == expected_sha256:
        return str(expected_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes(DOWNLOAD_CHUNK_BYTES):
                handle.write(chunk)
    actual = sha256_file(partial)
    if expected_sha256 is not None and actual != expected_sha256:
        partial.unlink()
        raise ChecksumMismatchError(f"{url}: expected {expected_sha256}, got {actual}")
    partial.replace(destination)
    return actual


def parse_source_time(date_text: str, time_text: str) -> datetime | None:
    """Parse the `src_date` (`DD/MM/YYYY`) and `source_tm` (`THH:MM:SSZ`) fields.

    Returns None for undated sources such as `Not Applicable` or a bare year.
    """
    try:
        day = datetime.strptime(date_text, "%d/%m/%Y").replace(tzinfo=UTC)
    except ValueError:
        return None
    try:
        clock = datetime.strptime(time_text, "T%H:%M:%SZ")
    except ValueError:
        return day
    return day.replace(hour=clock.hour, minute=clock.minute, second=clock.second)


def _member(archive: zipfile.ZipFile, layer: str, extension: str) -> str:
    pattern = re.compile(rf"_{re.escape(layer)}_r\d+_v\d+\.{extension}$")
    matches = [name for name in archive.namelist() if pattern.search(name)]
    if len(matches) != 1:
        raise EmsPackageError(f"expected one {layer} .{extension} member, found {matches}")
    return matches[0]


def _sources(archive: zipfile.ZipFile) -> dict[str, ImageSource]:
    rows = read_dbf(archive.read(_member(archive, "source", "dbf")))
    return {
        row["src_id"]: ImageSource(
            source_id=row["src_id"],
            name=row["source_nam"],
            acquired=parse_source_time(row["src_date"], row["source_tm"]),
            resolution=row["sensor_gsd"],
            phase=row["eventphase"],
        )
        for row in rows
    }


def read_lava_layer(package: Path, layer: str, lava_class: str) -> LavaLayer:
    """Extract the lava polygons and their source images from a vector package.

    Raises
    ------
    EmsPackageError
        If the layer is missing, holds no feature of `lava_class`, or a feature
        references an unknown source.
    """
    with zipfile.ZipFile(package) as archive:
        sources = _sources(archive)
        collection = json.loads(archive.read(_member(archive, layer, "json")))
    features = [
        feature
        for feature in collection["features"]
        if feature["properties"].get("obj_desc") == lava_class
    ]
    if not features:
        raise EmsPackageError(f"{package.name}: no '{lava_class}' feature in {layer}")
    source_ids = {str(feature["properties"]["dmg_src_id"]) for feature in features}
    missing = source_ids - sources.keys()
    if missing:
        raise EmsPackageError(f"{package.name}: unknown source ids {sorted(missing)}")
    return LavaLayer(
        geometries=tuple(feature["geometry"] for feature in features),
        sources=tuple(sources[source_id] for source_id in sorted(source_ids)),
        reported_area_ha=sum(float(feature["properties"].get("area", 0.0)) for feature in features),
    )
