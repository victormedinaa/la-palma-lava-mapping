"""The committed data manifest: scenes, EMS products, pairs and the date split."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from fractal_transunet.data.grid import Grid

PRE_EVENT_FILENAME = "pre_event.npz"


class Record(BaseModel):
    """Immutable manifest record."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SceneRecord(Record):
    """A Sentinel-2 item considered by the screen, kept or not."""

    item_id: str
    date: str
    acquired: str
    processing_baseline: str
    tile_cloud_cover: float
    window_invalid_fraction: float | None
    status: str
    hrefs: dict[str, str]


class SourceRecord(Record):
    """An image an EMS lava delineation was drawn from."""

    name: str
    acquired: str | None
    resolution: str


class ProductRecord(Record):
    """An EMS vector package with its checksum and the label time derived from it."""

    product_id: str
    url: str
    sha256: str
    label_time: str
    lava_sources: list[SourceRecord]
    reported_area_ha: float


class PairRecord(Record):
    """A scene date paired with an EMS product; `gap_days` is label minus scene time."""

    date: str
    scene_id: str
    product_id: str
    gap_days: float


class SplitRecord(Record):
    """Dates per split."""

    train: list[str]
    val: list[str]
    test: list[str]


class GridRecord(Record):
    """Serialised `Grid`."""

    crs: str
    left: float
    top: float
    height: int
    width: int

    def to_grid(self) -> Grid:
        return Grid(
            crs=self.crs, left=self.left, top=self.top, height=self.height, width=self.width
        )

    @classmethod
    def from_grid(cls, grid: Grid) -> "GridRecord":
        return cls(crs=grid.crs, left=grid.left, top=grid.top, height=grid.height, width=grid.width)


class DataManifest(Record):
    """Everything needed to rebuild the processed dataset."""

    provenance: dict[str, object]
    grid: GridRecord
    bands: list[str]
    pre_event_scene: str | None
    scenes: list[SceneRecord]
    products: list[ProductRecord]
    pairs: list[PairRecord]
    split: SplitRecord

    def scene(self, item_id: str) -> SceneRecord:
        """Look up a scene by item id; raises KeyError when absent."""
        for record in self.scenes:
            if record.item_id == item_id:
                return record
        raise KeyError(item_id)

    def product(self, product_id: str) -> ProductRecord:
        """Look up a product by id; raises KeyError when absent."""
        for record in self.products:
            if record.product_id == product_id:
                return record
        raise KeyError(product_id)


def load_manifest(path: Path) -> DataManifest:
    """Read and validate a manifest.

    Raises
    ------
    FileNotFoundError
        If the file is missing; the message names the command that creates it.
    """
    if not path.is_file():
        raise FileNotFoundError(f"data manifest not found: {path}; run `lava data manifest`")
    return DataManifest.model_validate_json(path.read_text())


def scene_path(processed_dir: Path, date: str) -> Path:
    """Location of the processed scene for `date`."""
    return processed_dir / f"{date}.npz"
