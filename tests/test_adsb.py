"""adsb.py: synthetic split tar -> iter_traces / extract_tracks / load_tracks / classify_type."""
import gzip
import io
import json
import tarfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from dopploc import adsb
from dopploc.dem import geoid_height

BASE = 1788825600.0  # 2026-09-08 00:00 UTC
FT, KT = 0.3048, 0.514444


def _pt(dt, lat, lon, baro, geom=None, gs=100.0, track=90.0, flags=0):
    return [dt, lat, lon, baro, gs, track, flags, 0, None, "adsb_icao", geom, None, None, None]


def _trace(icao, type_code, points):
    d = {"icao": icao, "r": "N" + icao, "dbFlags": 0, "desc": "whatever", "timestamp": BASE, "trace": points}
    if type_code is not None:
        d["t"] = type_code
    return d


TRACES = [
    # prop with geometric altitude: two legs separated by a 300 s gap, ground points at the start,
    # a duplicate timestamp, and one point far above the altitude cap
    _trace("a00001", "C172",
           [_pt(0, 40.70, -74.00, "ground"), _pt(5, 40.70, -74.00, "ground")]
           + [_pt(10 + 5 * i, 40.70 + 0.001 * i, -74.00, 2000, 2250) for i in range(10)]
           + [_pt(55, 40.709, -74.00, 2000, 2250)]  # duplicate t
           + [_pt(58, 40.71, -74.00, 30000, 30250)]  # too high
           + [_pt(400 + 5 * i, 40.80, -74.00 + 0.001 * i, 3000, 3250) for i in range(6)]),
    # turboprop, baro only (no geometric altitude at all)
    _trace("a00002", "PC12", [_pt(100 + 10 * i, 40.9, -73.5 + 0.002 * i, 5000) for i in range(8)]),
    # jet
    _trace("a00003", "B738", [_pt(10 * i, 40.6, -73.8 + 0.01 * i, 3000, 3200) for i in range(8)]),
    # unknown type, partly without geometric altitude -> baro corrected by its own geom offset
    _trace("a00004", None,
           [_pt(0, 41.0, -73.0, 1000, 1400), _pt(10, 41.0, -73.01, 1000, None), _pt(20, 41.0, -73.02, 1000, 1400)]),
    # helicopter outside the NYC box
    _trace("a00005", "R44", [_pt(10 * i, 34.0, -118.0 + 0.001 * i, 800, 900) for i in range(5)]),
    # prop that never leaves the ground
    _trace("a00006", "SR22", [_pt(10 * i, 40.7, -74.1, "ground") for i in range(5)]),
]
NYC = (40.2, -74.6, 41.5, -72.6)


@pytest.fixture()
def parts(tmp_path):
    """A tar with gzip'd trace files (plus unrelated members), split into 3 byte-chunks."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        add("./LICENSE-cc0.txt", b"cc0")
        add("./acas/acas.csv.gz", gzip.compress(b"x,y\n"))
        for d in TRACES:
            add(f"./traces/{d['icao'][-2:]}/trace_full_{d['icao']}.json", gzip.compress(json.dumps(d).encode()))
    data = buf.getvalue()
    cut = len(data) // 3 + 7  # deliberately not on a 512-byte block boundary
    paths = []
    for i, suffix in enumerate(("aa", "ab", "ac")):
        p = tmp_path / f"day.tar.{suffix}"
        p.write_bytes(data[i * cut:(i + 1) * cut] if i < 2 else data[2 * cut:])
        paths.append(p)
    return paths


def test_classify_type():
    for code in ("C172", "SR22", "PC12", "DH8D", "c172", " P28A "):
        assert adsb.classify_type(code) == "prop", code
    for code in ("B738", "A320", "C25B"):
        assert adsb.classify_type(code) == "jet", code
    for code in ("R44", "EC35"):
        assert adsb.classify_type(code) == "heli", code
    for code in (None, "", "ZZZZ", "GLID", "BALL"):
        assert adsb.classify_type(code) == "unknown", code
    # desc is only used when it is a Doc 8643 description code and the designator is unknown
    assert adsb.classify_type("ZZZZ", "L2T") == "prop"
    assert adsb.classify_type(None, "L2J") == "jet"
    assert adsb.classify_type(None, "H1P") == "heli"
    assert adsb.classify_type("ZZZZ", "CESSNA 172 Skyhawk") == "unknown"
    assert adsb.classify_type("B738", "L1P") == "jet"


def test_iter_traces(parts):
    got = list(adsb.iter_traces(parts))
    assert [d["icao"] for d in got] == [d["icao"] for d in TRACES]
    assert got[0]["trace"][0][3] == "ground"
    assert got[0]["timestamp"] == BASE


def test_iter_traces_truncated(parts):
    parts[-1].write_bytes(parts[-1].read_bytes()[:100])  # simulate a download in progress
    got = list(adsb.iter_traces(parts))
    assert 0 < len(got) < len(TRACES)


@pytest.mark.parametrize("workers", [0, 2])
def test_extract_tracks(parts, tmp_path, workers):
    out = tmp_path / "tracks.parquet"
    n = adsb.extract_tracks(parts, out, workers=workers, progress=False)
    df = pq.read_table(out).to_pandas()
    assert n == len(df)
    assert list(df.columns) == list(adsb.COLUMNS)
    assert set(df["icao"]) == {"a00001", "a00002", "a00004", "a00005"}  # jet and ground-only dropped
    assert df[["icao", "t"]].apply(tuple, axis=1).is_monotonic_increasing
    assert not df[["t", "lat", "lon", "alt"]].isna().any().any()
    assert df["alt"].max() <= 6000.0

    a1 = df[df.icao == "a00001"]
    assert len(a1) == 17  # 10 + duplicate + 6; ground and the 30000 ft point are gone
    assert a1["t"].min() == BASE + 10
    assert set(a1["category"]) == {"prop"} and set(a1["type_code"]) == {"C172"}
    np.testing.assert_allclose(a1["gs"], 100.0 * KT, rtol=1e-6)
    # geometric altitude is ellipsoidal: MSL = h - N
    exp = 2250 * FT - float(geoid_height(40.70, -74.00))
    assert abs(a1["alt"].iloc[0] - exp) < 0.5
    assert a1["alt"].iloc[0] > 2250 * FT + 25  # geoid is about -32 m around New York

    a2 = df[df.icao == "a00002"]
    np.testing.assert_allclose(a2["alt"], 5000 * FT, atol=0.01)  # baro only: used as is
    a4 = df[df.icao == "a00004"].sort_values("t")
    assert set(a4["category"]) == {"unknown"}
    assert abs(a4["alt"].iloc[1] - a4["alt"].iloc[0]) < 1.0  # baro point lifted to the geometric level
    assert set(df[df.icao == "a00005"]["category"]) == {"heli"}

    # dictionary-encoded strings
    schema = pq.read_schema(out)
    for c in ("icao", "type_code", "category"):
        assert str(schema.field(c).type).startswith("dictionary")


def test_extract_filters(parts, tmp_path):
    out = tmp_path / "nyc.parquet"
    adsb.extract_tracks(parts, out, bbox=NYC, exclude_jets=False, workers=0, progress=False)
    df = pq.read_table(out).to_pandas()
    assert set(df["icao"]) == {"a00001", "a00002", "a00003", "a00004"}
    assert set(df[df.icao == "a00003"]["category"]) == {"jet"}

    adsb.extract_tracks(parts, out, t_min=BASE + 390, t_max=BASE + 410, workers=0, progress=False)
    df = pq.read_table(out).to_pandas()
    assert set(df["icao"]) == {"a00001"} and len(df) == 3

    adsb.extract_tracks(parts, out, max_alt_m=700.0, workers=0, progress=False)
    assert set(pq.read_table(out).to_pandas()["icao"]) == {"a00004", "a00005"}

    assert adsb.extract_tracks(parts, out, bbox=(0, 0, 1, 1), workers=0, progress=False) == 0
    assert adsb.load_tracks(out) == []


def test_load_tracks(parts, tmp_path):
    out = tmp_path / "tracks.parquet"
    adsb.extract_tracks(parts, out, workers=0, progress=False)
    tracks = adsb.load_tracks(out)
    for tr in tracks:
        assert len(tr.t) >= 3
        assert np.all(np.diff(tr.t) > 0)
        assert np.all(np.diff(tr.t) <= 60.0)
        assert tr.t.dtype == np.float64 and tr.alt.dtype == np.float64
        assert np.isfinite(tr.lat).all() and np.isfinite(tr.lon).all() and np.isfinite(tr.alt).all()
        assert len(tr.t) == len(tr.lat) == len(tr.lon) == len(tr.alt) == len(tr.gs)
    legs = [tr for tr in tracks if tr.icao == "a00001"]
    assert [len(tr.t) for tr in legs] == [10, 6]  # split at the gap, duplicate timestamp removed
    assert legs[0].type_code == "C172" and legs[0].category == "prop"
    assert {tr.icao for tr in tracks} == {"a00001", "a00002", "a00004", "a00005"}
    assert next(tr for tr in tracks if tr.icao == "a00004").type_code is None

    assert {tr.icao for tr in adsb.load_tracks(out, bbox=NYC)} == {"a00001", "a00002", "a00004"}
    assert {tr.icao for tr in adsb.load_tracks(out, categories=["heli"])} == {"a00005"}
    late = adsb.load_tracks(out, t_min=BASE + 300)
    assert [(tr.icao, len(tr.t)) for tr in late] == [("a00001", 6)]
    # a time window that leaves fewer than 3 points of a leg drops it
    assert adsb.load_tracks(out, t_min=BASE + 400, t_max=BASE + 406) == []


def test_subset_and_cli(parts, tmp_path):
    full, nyc = tmp_path / "full.parquet", tmp_path / "nyc.parquet"
    assert adsb.main(["extract", "--parts", *map(str, parts), "--out", str(full), "--workers", "0"]) == 0
    assert adsb.main(["subset", "--in", str(full), "--out", str(nyc), "--bbox", *map(str, NYC)]) == 0
    df = pq.read_table(nyc).to_pandas()
    assert set(df["icao"]) == {"a00001", "a00002", "a00004"}
    assert {tr.icao for tr in adsb.load_tracks(nyc)} == {"a00001", "a00002", "a00004"}


@pytest.mark.network
def test_release_listing(tmp_path):
    import requests

    r = requests.get(adsb.RELEASE_API.format(year=2026, tag="v2026.09.08-planes-readsb-prod-0"), timeout=60)
    assert r.status_code == 200
    names = sorted(a["name"] for a in r.json()["assets"])
    assert names[0].endswith(".tar.aa")
