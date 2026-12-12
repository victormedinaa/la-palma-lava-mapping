import csv
from pathlib import Path

import numpy as np
import pytest

from fractal_transunet.data.manifest import load_manifest, scene_path
from fractal_transunet.data.scenes import SceneArrays, save_scene
from fractal_transunet.scl_census import census, class_shares, write_census

COMMITTED_MANIFEST = Path("data/manifest.json")
THIN_CIRRUS = 10
DARK_AREA = 2
WATER = 6


def test_class_shares_match_hand_counts():
    scl = np.array([[10, 10, 2], [6, 6, 6]], dtype=np.uint8)
    lava = np.array([[True, True, True], [False, False, False]])
    shares = {share.scl_class: share for share in class_shares(scl, lava)}
    assert len(shares) == 12
    assert shares[THIN_CIRRUS].lava_pixels == 2
    assert shares[THIN_CIRRUS].lava_fraction == pytest.approx(0.6667)
    assert shares[DARK_AREA].lava_fraction == pytest.approx(0.3333)
    assert shares[WATER].other_fraction == 1.0
    assert sum(s.lava_pixels for s in shares.values()) == 3


def test_class_shares_reject_mismatched_shapes_and_unknown_classes():
    with pytest.raises(ValueError, match="shape"):
        class_shares(np.zeros((2, 2), np.uint8), np.zeros((2, 3), bool))
    with pytest.raises(ValueError, match="not a Sen2Cor class"):
        class_shares(np.full((2, 2), 12, np.uint8), np.zeros((2, 2), bool))


def test_census_reads_the_paired_scene_and_its_label(tmp_path):
    manifest = load_manifest(COMMITTED_MANIFEST)
    pair = manifest.pairs[1]
    label = np.zeros((4, 4), np.uint8)
    label[:2] = 1
    scene = SceneArrays(
        date=pair.date,
        processing_baseline="03.00",
        bands=np.zeros((6, 4, 4), np.uint16),
        valid=np.ones((4, 4), bool),
        label=label,
    )
    save_scene(scene, scene_path(tmp_path, pair.date))
    requested = []

    def fake_reader(record, grid):
        requested.append(record.item_id)
        return np.where(label > 0, THIN_CIRRUS, WATER).astype(np.uint8)

    shares = census(manifest, tmp_path, pair.date, fake_reader)
    assert requested == [pair.scene_id]
    assert shares[THIN_CIRRUS].lava_fraction == 1.0
    write_census(shares, tmp_path / "out.csv")
    rows = list(csv.DictReader((tmp_path / "out.csv").open()))
    assert rows[THIN_CIRRUS]["lava_pixels"] == "8"


def test_census_rejects_unpaired_date(tmp_path):
    with pytest.raises(KeyError, match="not a paired date"):
        census(load_manifest(COMMITTED_MANIFEST), tmp_path, "1999-01-01", lambda r, g: None)
