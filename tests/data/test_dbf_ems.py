import hashlib
import json
import struct
import zipfile
from datetime import UTC, datetime

import httpx
import pytest

from fractal_transunet.data.dbf import DbfFormatError, read_dbf
from fractal_transunet.data.ems import (
    ChecksumMismatchError,
    EmsPackageError,
    download,
    parse_source_time,
    read_lava_layer,
)


def build_dbf(fields, rows, deleted=()):
    header_length = 32 + 32 * len(fields) + 1
    record_length = 1 + sum(length for _, length in fields)
    out = bytearray(
        struct.pack("<BBBBIHH20x", 3, 121, 1, 1, len(rows), header_length, record_length)
    )
    for name, length in fields:
        out += name.encode().ljust(11, b"\0") + b"C" + b"\0" * 4 + bytes([length]) + b"\0" * 15
    out += b"\x0d"
    for index, row in enumerate(rows):
        out += b"*" if index in deleted else b" "
        for name, length in fields:
            out += row[name].encode("latin-1").ljust(length)
    return bytes(out)


SOURCE_FIELDS = [
    ("source_nam", 20),
    ("src_date", 12),
    ("source_tm", 12),
    ("sensor_gsd", 10),
    ("eventphase", 12),
    ("src_id", 4),
]


def source_rows():
    return [
        {
            "source_nam": "SRTM",
            "src_date": "2009",
            "source_tm": "Not Applicable",
            "sensor_gsd": "90.0 m",
            "eventphase": "Pre-event",
            "src_id": "991",
        },
        {
            "source_nam": "COSMO-SkyMed",
            "src_date": "24/10/2021",
            "source_tm": "T07:14:00Z",
            "sensor_gsd": "1.0 m",
            "eventphase": "Post-event",
            "src_id": "26",
        },
        {
            "source_nam": "Pleiades-1A-1B",
            "src_date": "25/10/2021",
            "source_tm": "T12:06:00Z",
            "sensor_gsd": "0.5 m",
            "eventphase": "Post-event",
            "src_id": "27",
        },
    ]


def square(x0, y0, size):
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Polygon", "coordinates": [ring]}


def write_package(path, features):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "EMSR546_AOI01_GRA_MONIT30_source_r1_v1.dbf", build_dbf(SOURCE_FIELDS, source_rows())
        )
        archive.writestr(
            "EMSR546_AOI01_GRA_MONIT30_observedEventA_r1_v1.json",
            json.dumps({"type": "FeatureCollection", "features": features}),
        )


def feature(desc, source_id, area):
    return {
        "type": "Feature",
        "properties": {"obj_desc": desc, "dmg_src_id": source_id, "area": area},
        "geometry": square(-17.9, 28.6, 0.001),
    }


def test_read_dbf_returns_rows_and_skips_deleted():
    rows = read_dbf(build_dbf(SOURCE_FIELDS, source_rows(), deleted={0}))
    assert [row["src_id"] for row in rows] == ["26", "27"]
    assert rows[0]["source_nam"] == "COSMO-SkyMed"


def test_read_dbf_rejects_truncated_bytes():
    with pytest.raises(DbfFormatError):
        read_dbf(build_dbf(SOURCE_FIELDS, source_rows())[:-10])


def test_parse_source_time_handles_dates_times_and_years():
    assert parse_source_time("24/10/2021", "T07:14:00Z") == datetime(
        2021, 10, 24, 7, 14, tzinfo=UTC
    )
    assert parse_source_time("24/10/2021", "Not Applicable") == datetime(2021, 10, 24, tzinfo=UTC)
    assert parse_source_time("2009", "Not Applicable") is None


def test_lava_layer_keeps_lava_features_and_uses_latest_source(tmp_path):
    package = tmp_path / "p.zip"
    write_package(
        package,
        [
            feature("Lava flow", 26, 10.0),
            feature("Lava flow", 27, 5.0),
            feature("Ash fall", 27, 99.0),
        ],
    )
    layer = read_lava_layer(package, "observedEventA", "Lava flow")
    assert len(layer.geometries) == 2
    assert layer.reported_area_ha == 15.0
    assert layer.label_time == datetime(2021, 10, 25, 12, 6, tzinfo=UTC)


def test_lava_layer_without_lava_raises(tmp_path):
    package = tmp_path / "p.zip"
    write_package(package, [feature("Ash fall", 26, 1.0)])
    with pytest.raises(EmsPackageError, match="no 'Lava flow'"):
        read_lava_layer(package, "observedEventA", "Lava flow")


def test_lava_layer_with_unknown_source_raises(tmp_path):
    package = tmp_path / "p.zip"
    write_package(package, [feature("Lava flow", 5, 1.0)])
    with pytest.raises(EmsPackageError, match="unknown source"):
        read_lava_layer(package, "observedEventA", "Lava flow")


def serving(payload):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_download_verifies_checksum_and_skips_cached_file(tmp_path):
    payload = b"vector package bytes"
    digest = hashlib.sha256(payload).hexdigest()
    client, calls = serving(payload)
    target = tmp_path / "a.zip"
    assert download(client, "https://example.org/a.zip", target, digest) == digest
    assert download(client, "https://example.org/a.zip", target, digest) == digest
    assert len(calls) == 1
    assert target.read_bytes() == payload


def test_download_rejects_wrong_checksum_and_leaves_no_file(tmp_path):
    client, _ = serving(b"tampered")
    target = tmp_path / "a.zip"
    with pytest.raises(ChecksumMismatchError):
        download(client, "https://example.org/a.zip", target, "0" * 64)
    assert not target.exists()
    assert not list(tmp_path.iterdir())


def test_download_raises_on_http_error(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(httpx.HTTPStatusError):
        download(client, "https://example.org/missing.zip", tmp_path / "m.zip", None)
