"""Build the data manifest from live sources, then fetch and rasterise what it lists."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import numpy as np

from fractal_transunet.config import DataConfig
from fractal_transunet.data.ems import (
    EmsProduct,
    LavaLayer,
    download,
    read_lava_layer,
    read_products_csv,
)
from fractal_transunet.data.grid import Grid, grid_from_lonlat
from fractal_transunet.data.labels import rasterize_lonlat
from fractal_transunet.data.manifest import (
    PRE_EVENT_FILENAME,
    DataManifest,
    GridRecord,
    PairRecord,
    ProductRecord,
    SceneRecord,
    SourceRecord,
    SplitRecord,
    scene_path,
)
from fractal_transunet.data.pairing import pair_closest
from fractal_transunet.data.scenes import SceneArrays, raster_bounds, read_on_grid, save_scene
from fractal_transunet.data.screening import invalid_fraction, valid_mask
from fractal_transunet.data.split import split_by_date
from fractal_transunet.data.stac import SceneItem, SceneQuery, fetch_token, search_scenes, sign
from fractal_transunet.provenance import provenance

LOGGER = logging.getLogger(__name__)
SCL_ASSET = "SCL"
HTTP_TIMEOUT_S = 120.0
STATUS_KEPT = "kept"


@dataclass(frozen=True)
class ScreenedScene:
    """A STAC item with its invalid fraction over the grid (None if not read)."""

    item: SceneItem
    invalid: float | None
    status: str


def http_client() -> httpx.Client:
    """HTTP client used for STAC, token and EMS requests."""
    return httpx.Client(timeout=HTTP_TIMEOUT_S, follow_redirects=True)


def _screen(
    items: list[SceneItem], grid: Grid, config: DataConfig, token: str
) -> list[ScreenedScene]:
    screened: list[ScreenedScene] = []
    for item in items:
        if item.processing_baseline != config.stac.processing_baseline:
            screened.append(ScreenedScene(item, None, "dropped: processing baseline"))
            continue
        scl = read_on_grid(sign(item.hrefs[SCL_ASSET], token), grid).astype(np.uint8)
        fraction = invalid_fraction(scl)
        status = (
            STATUS_KEPT if fraction <= config.max_invalid_fraction else "dropped: invalid fraction"
        )
        LOGGER.info("%s invalid %.3f %s", item.item_id, fraction, status)
        screened.append(ScreenedScene(item, fraction, status))
    return screened


def _products(client: httpx.Client, config: DataConfig) -> list[tuple[EmsProduct, str, LavaLayer]]:
    products = []
    for product in read_products_csv(config.ems.products_csv):
        path = config.raw_dir / "ems" / product.filename
        digest = download(client, product.url, path, expected_sha256=None)
        layer = read_lava_layer(path, config.ems.lava_layer, config.ems.lava_class)
        LOGGER.info("%s label time %s", product.product_id, layer.label_time.isoformat())
        products.append((product, digest, layer))
    return products


def _product_record(product: EmsProduct, digest: str, layer: LavaLayer) -> ProductRecord:
    return ProductRecord(
        product_id=product.product_id,
        url=product.url,
        sha256=digest,
        label_time=layer.label_time.isoformat(),
        lava_sources=[
            SourceRecord(
                name=source.name,
                acquired=source.acquired.isoformat() if source.acquired else None,
                resolution=source.resolution,
            )
            for source in layer.sources
        ],
        reported_area_ha=round(layer.reported_area_ha, 3),
    )


def _scene_record(scene: ScreenedScene) -> SceneRecord:
    return SceneRecord(
        item_id=scene.item.item_id,
        date=scene.item.acquired.date().isoformat(),
        acquired=scene.item.acquired.isoformat(),
        processing_baseline=scene.item.processing_baseline,
        tile_cloud_cover=round(scene.item.cloud_cover, 3),
        window_invalid_fraction=None if scene.invalid is None else round(scene.invalid, 4),
        status=scene.status,
        hrefs={band: scene.item.hrefs[band] for band in sorted(scene.item.hrefs)},
    )


def _clearest(scenes: list[ScreenedScene]) -> str | None:
    if not scenes:
        return None
    return min(
        scenes, key=lambda scene: scene.invalid if scene.invalid is not None else 1.0
    ).item.item_id


def _onset(config: DataConfig) -> datetime:
    return datetime.combine(config.eruption_onset, datetime.min.time(), tzinfo=UTC)


Products = list[tuple[EmsProduct, str, LavaLayer]]


def _collect(config: DataConfig) -> tuple[list[ScreenedScene], Grid, Products]:
    query = SceneQuery(
        search_url=config.stac.search_url,
        collection=config.stac.collection,
        bbox=config.aoi_lonlat,
        start=config.stac.start.isoformat(),
        end=config.stac.end.isoformat(),
        mgrs_tile=config.stac.mgrs_tile,
    )
    with http_client() as client:
        items = search_scenes(client, query)
        token = fetch_token(client, config.stac.token_url)
        if not items:
            raise ValueError(f"no {config.stac.mgrs_tile} scenes found")
        coverage = raster_bounds(sign(items[0].hrefs[SCL_ASSET], token))
        grid = grid_from_lonlat(config.aoi_lonlat, config.stac.crs, config.patch_size, coverage)
        return _screen(items, grid, config, token), grid, _products(client, config)


def build_manifest(config: DataConfig) -> DataManifest:
    """Search, screen, download EMS products, pair and split.

    Scenes after the onset whose invalid fraction is at most
    `max_invalid_fraction` are paired with the EMS product of nearest label
    time. The pre-event reference is the kept scene before the onset with the
    smallest invalid fraction.
    """
    screened, probe, products = _collect(config)
    kept = [scene for scene in screened if scene.status == STATUS_KEPT]
    post = [scene for scene in kept if scene.item.acquired >= _onset(config)]
    pre = [scene for scene in kept if scene.item.acquired < _onset(config)]
    pairs = pair_closest(
        [(scene.item.item_id, scene.item.acquired) for scene in post],
        [(product.product_id, layer.label_time) for product, _, layer in products],
        config.max_label_gap_days,
    )
    dates = {scene.item.item_id: scene.item.acquired.date().isoformat() for scene in post}
    split = split_by_date(
        [dates[pair.scene_id] for pair in pairs], config.split.val_dates, config.split.test_dates
    )
    return DataManifest(
        provenance=provenance(seed=None),
        grid=GridRecord.from_grid(probe),
        bands=list(config.bands),
        pre_event_scene=_clearest(pre),
        scenes=[_scene_record(scene) for scene in screened],
        products=[_product_record(*entry) for entry in products],
        pairs=[
            PairRecord(
                date=dates[pair.scene_id],
                scene_id=pair.scene_id,
                product_id=pair.label_id,
                gap_days=pair.gap_days,
            )
            for pair in pairs
        ],
        split=SplitRecord(train=list(split.train), val=list(split.val), test=list(split.test)),
    )


def _read_scene(record: SceneRecord, manifest: DataManifest, token: str) -> SceneArrays:
    grid = manifest.grid.to_grid()
    bands = np.stack(
        [read_on_grid(sign(record.hrefs[band], token), grid) for band in manifest.bands]
    ).astype(np.uint16)
    scl = read_on_grid(sign(record.hrefs[SCL_ASSET], token), grid).astype(np.uint8)
    return SceneArrays(
        date=record.date,
        processing_baseline=record.processing_baseline,
        bands=bands,
        valid=valid_mask(scl),
        label=np.zeros((grid.height, grid.width), dtype=np.uint8),
    )


def fetch(config: DataConfig, manifest: DataManifest) -> None:
    """Download the paired EMS packages (verifying SHA-256) and the paired scenes onto the grid.

    Writes one `.npz` per paired date and one for the pre-event scene into
    `config.processed_dir`.
    """
    grid = manifest.grid.to_grid()
    with http_client() as client:
        token = fetch_token(client, config.stac.token_url)
        for pair in manifest.pairs:
            product = manifest.product(pair.product_id)
            package = config.raw_dir / "ems" / product.url.rsplit("/", 1)[-1]
            download(client, product.url, package, expected_sha256=product.sha256)
            layer = read_lava_layer(package, config.ems.lava_layer, config.ems.lava_class)
            scene = _read_scene(manifest.scene(pair.scene_id), manifest, token)
            labelled = SceneArrays(
                date=scene.date,
                processing_baseline=scene.processing_baseline,
                bands=scene.bands,
                valid=scene.valid,
                label=rasterize_lonlat(layer.geometries, grid),
            )
            save_scene(labelled, scene_path(config.processed_dir, pair.date))
            LOGGER.info("%s lava pixels %d", pair.date, int(labelled.label.sum()))
        if manifest.pre_event_scene is not None:
            pre = _read_scene(manifest.scene(manifest.pre_event_scene), manifest, token)
            save_scene(pre, config.processed_dir / PRE_EVENT_FILENAME)
