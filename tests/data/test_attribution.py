from pathlib import Path

from fractal_transunet.data.attribution import (
    ATTRIBUTION_FILENAME,
    SENTINEL_NOTICE,
    labelled_products,
    notices,
    write_attribution,
)
from fractal_transunet.data.manifest import PairRecord, load_manifest
from fractal_transunet.figures import credit_line

COMMITTED_MANIFEST = Path("data/manifest.json")


def test_committed_manifest_owes_sentinel_notice_and_one_line_per_labelling_product():
    manifest = load_manifest(COMMITTED_MANIFEST)
    lines = notices(manifest)
    assert lines[0] == "Contains modified Copernicus Sentinel data 2021"
    assert lines[1] == "Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT06]"
    assert len(lines) == 1 + len(manifest.pairs)


def test_products_follow_date_order_without_duplicates():
    manifest = load_manifest(COMMITTED_MANIFEST)
    first = manifest.pairs[0]
    repeated = PairRecord(date="2099-01-01", scene_id="x", product_id=first.product_id, gap_days=0)
    shuffled = manifest.model_copy(update={"pairs": [*reversed(manifest.pairs), repeated]})
    assert labelled_products(shuffled) == [pair.product_id for pair in manifest.pairs]


def test_synthetic_manifest_owes_nothing_and_writes_no_file(tmp_path):
    manifest = load_manifest(COMMITTED_MANIFEST).model_copy(
        update={
            "scenes": [],
            "products": [],
            "pairs": [
                PairRecord(date="2021-01-01", scene_id="s", product_id="synthetic", gap_days=0)
            ],
        }
    )
    assert notices(manifest) == []
    assert credit_line(manifest) == ""
    assert write_attribution(manifest, tmp_path) is None
    assert not (tmp_path / ATTRIBUTION_FILENAME).exists()


def test_written_file_and_figure_credit_carry_both_notices(tmp_path):
    manifest = load_manifest(COMMITTED_MANIFEST)
    path = write_attribution(manifest, tmp_path)
    assert path is not None
    assert path.read_text(encoding="utf-8").splitlines() == notices(manifest)
    credit = credit_line(manifest)
    assert credit.startswith(SENTINEL_NOTICE)
    assert "[EMSR546: AOI 01 La Palma: MONIT06, MONIT12," in credit
