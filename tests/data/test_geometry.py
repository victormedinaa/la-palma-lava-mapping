from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.warp import transform_geom

from fractal_transunet.data.grid import Grid, grid_from_lonlat
from fractal_transunet.data.labels import rasterize_lonlat
from fractal_transunet.data.pairing import pair_closest
from fractal_transunet.data.scenes import GridMismatchError, read_on_grid, to_reflectance
from fractal_transunet.data.screening import invalid_fraction, valid_mask
from fractal_transunet.data.split import patch_origins, split_by_date

CRS = "EPSG:32627"


def test_grid_is_snapped_clipped_and_whole_patches():
    coverage = (790000.0, 3150000.0, 809760.0, 3180000.0)
    grid = grid_from_lonlat((-17.948285, 28.552031, -17.832656, 28.65612), CRS, 64, coverage)
    assert grid.left % 20 == 0
    assert grid.top % 20 == 0
    assert grid.height % 64 == 0
    assert grid.width % 64 == 0
    left, _, right, _ = grid.bounds
    assert right <= coverage[2]
    assert left >= coverage[0]


def test_grid_smaller_than_a_patch_raises():
    with pytest.raises(ValueError, match="smaller than one"):
        grid_from_lonlat((-17.9, 28.6, -17.899, 28.601), CRS, 64, (0.0, 0.0, 1e7, 1e7))


def test_rasterize_hand_built_square_onto_small_grid():
    grid = Grid(crs="EPSG:32628", left=0.0, top=100.0, height=10, width=10)
    square_utm = {
        "type": "Polygon",
        "coordinates": [[[20.0, 80.0], [60.0, 80.0], [60.0, 40.0], [20.0, 40.0], [20.0, 80.0]]],
    }
    square_lonlat = transform_geom("EPSG:32628", "EPSG:4326", square_utm)
    mask = rasterize_lonlat([square_lonlat], grid)
    expected = np.zeros((10, 10), dtype=np.uint8)
    expected[2:6, 2:6] = 1
    np.testing.assert_array_equal(mask, expected)


def test_rasterize_empty_list_gives_zeros():
    grid = Grid(crs=CRS, left=0.0, top=100.0, height=4, width=6)
    assert rasterize_lonlat([], grid).shape == (4, 6)
    assert rasterize_lonlat([], grid).sum() == 0


def test_valid_mask_rejects_cloud_and_keeps_cirrus_and_shadow():
    scl = np.array([[0, 1, 2, 3], [8, 9, 10, 6]], dtype=np.uint8)
    np.testing.assert_array_equal(
        valid_mask(scl), [[False, False, True, True], [False, False, True, True]]
    )
    assert invalid_fraction(scl) == 0.5


def test_reflectance_offset_depends_on_baseline():
    dn = np.array([1000, 3000], dtype=np.uint16)
    np.testing.assert_allclose(to_reflectance(dn, "03.00"), [0.1, 0.3])
    np.testing.assert_allclose(to_reflectance(dn, "04.00"), [0.0, 0.2])


def write_raster(path, data, pixel, left, top):
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": data.dtype,
        "crs": CRS,
        "transform": Affine(pixel, 0, left, 0, -pixel, top),
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(data, 1)


def test_read_on_grid_windows_10m_and_upsamples_20m(tmp_path):
    fine = np.arange(100, dtype=np.uint16).reshape(10, 10)
    coarse = np.arange(25, dtype=np.uint16).reshape(5, 5)
    write_raster(tmp_path / "fine.tif", fine, 10.0, 0.0, 100.0)
    write_raster(tmp_path / "coarse.tif", coarse, 20.0, 0.0, 100.0)
    grid = Grid(crs=CRS, left=20.0, top=80.0, height=4, width=4)
    np.testing.assert_array_equal(read_on_grid(str(tmp_path / "fine.tif"), grid), fine[2:6, 2:6])
    expected = np.repeat(np.repeat(coarse[1:3, 1:3], 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(read_on_grid(str(tmp_path / "coarse.tif"), grid), expected)


def test_read_on_grid_rejects_window_outside_raster_and_wrong_crs(tmp_path):
    write_raster(tmp_path / "fine.tif", np.zeros((10, 10), dtype=np.uint16), 10.0, 0.0, 100.0)
    with pytest.raises(GridMismatchError, match="outside"):
        read_on_grid(
            str(tmp_path / "fine.tif"), Grid(crs=CRS, left=60.0, top=100.0, height=4, width=8)
        )
    with pytest.raises(GridMismatchError, match="CRS"):
        read_on_grid(
            str(tmp_path / "fine.tif"),
            Grid(crs="EPSG:32628", left=0.0, top=100.0, height=2, width=2),
        )


T0 = datetime(2021, 10, 1, 12, tzinfo=UTC)


def test_pairing_picks_closest_label_and_respects_max_gap():
    scenes = [("s1", T0), ("s2", T0 + timedelta(days=10))]
    labels = [
        ("early", T0 - timedelta(days=1)),
        ("close", T0 + timedelta(hours=3)),
        ("late", T0 + timedelta(days=7)),
    ]
    pairs = pair_closest(scenes, labels, max_gap_days=1.5)
    assert [(pair.scene_id, pair.label_id) for pair in pairs] == [("s1", "close")]
    assert pairs[0].gap_days == 0.125


def test_pairing_tie_prefers_earlier_label():
    labels = [("before", T0 - timedelta(hours=6)), ("after", T0 + timedelta(hours=6))]
    assert pair_closest([("s", T0)], labels, 1.0)[0].label_id == "before"


def test_pairing_rejects_empty_labels():
    with pytest.raises(ValueError, match="no labels"):
        pair_closest([("s", T0)], [], 1.0)


def test_date_split_is_chronological_and_disjoint():
    dates = ["2021-10-05", "2021-09-25", "2021-12-14", "2021-11-19", "2021-10-30", "2021-12-09"]
    split = split_by_date(dates, val_dates=1, test_dates=2)
    assert split.train == ("2021-09-25", "2021-10-05", "2021-10-30")
    assert split.val == ("2021-11-19",)
    assert split.test == ("2021-12-09", "2021-12-14")
    assert max(split.train) < min(split.val) <= max(split.val) < min(split.test)
    assert not set(split.train) & set(split.test)


def test_date_split_rejects_too_few_dates_and_duplicates():
    with pytest.raises(ValueError, match="cannot split"):
        split_by_date(["2021-10-01", "2021-10-02"], 1, 1)
    with pytest.raises(ValueError, match="unique"):
        split_by_date(["2021-10-01", "2021-10-01", "2021-10-03"], 1, 1)


def test_patch_origins_tile_without_overlap():
    origins = patch_origins(128, 192, 64)
    assert len(origins) == 6
    assert len(set(origins)) == 6
    with pytest.raises(ValueError, match="multiple"):
        patch_origins(100, 64, 64)
