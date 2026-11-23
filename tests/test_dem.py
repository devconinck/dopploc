"""dem.py: bilinear interpolation on a synthetic tile, missing tiles, voids, ConstantDEM, geoid."""
import gzip

import numpy as np
import pytest

from dopploc.dem import DEM, ConstantDEM, geoid_height, tile_name

N = 3601


def _write_tile(cache, name, arr):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{name}.hgt.gz").write_bytes(gzip.compress(arr.astype(">i2").tobytes(), 1))


@pytest.fixture()
def dem(tmp_path):
    """Tile N40W074 holding the plane elev = 100 + 1000*(lat-40) + 500*(lon+74), with one void."""
    rows = np.arange(N)[:, None]
    cols = np.arange(N)[None, :]
    lat = 41.0 - rows / (N - 1)
    lon = -74.0 + cols / (N - 1)
    arr = np.round(100 + 1000 * (lat - 40.0) + 500 * (lon + 74.0)).astype(np.int16)
    arr[0, 0] = -32768  # void at the NW corner (41, -74)
    _write_tile(tmp_path, "N40W074", arr)
    return DEM(cache_dir=tmp_path, download=False)


def test_tile_name():
    assert tile_name(40, -74) == "N40W074"
    assert tile_name(-1, 5) == "S01E005"
    assert tile_name(0, -1) == "N00W001"


def test_bilinear_plane(dem):
    rng = np.random.default_rng(0)
    lat = rng.uniform(40.0, 40.99, 200)
    lon = rng.uniform(-74.0, -73.0, 200)
    exp = 100 + 1000 * (lat - 40.0) + 500 * (lon + 74.0)
    np.testing.assert_allclose(dem.elevation(lat, lon), exp, atol=0.6)  # int16 rounding only
    # exact grid nodes and tile edges
    assert dem.elevation(40.0, -74.0) == pytest.approx(100.0)
    assert dem.elevation(40.0, -73.0 - 1e-12) == pytest.approx(600.0, abs=0.01)
    assert dem.elevation(40.5, -73.5) == pytest.approx(850.0, abs=0.6)


def test_bilinear_between_nodes(tmp_path):
    arr = np.zeros((N, N), dtype=np.int16)
    arr[N - 1, 0], arr[N - 1, 1], arr[N - 2, 0], arr[N - 2, 1] = 10, 20, 30, 40  # SW corner cell
    _write_tile(tmp_path, "N10E020", arr)
    d = DEM(cache_dir=tmp_path, download=False)
    s = 1.0 / (N - 1)
    assert d.elevation(10.0, 20.0) == pytest.approx(10.0)
    assert d.elevation(10.0, 20.0 + 0.5 * s) == pytest.approx(15.0)
    assert d.elevation(10.0 + 0.5 * s, 20.0) == pytest.approx(20.0)
    assert d.elevation(10.0 + 0.5 * s, 20.0 + 0.5 * s) == pytest.approx(25.0)
    assert d.elevation(10.0 + 0.25 * s, 20.0 + 0.75 * s) == pytest.approx(22.5)


def test_broadcast_missing_and_void(dem):
    lat = np.array([40.2, 40.4, 40.6])[:, None]
    lon = np.array([-73.8, -73.2])[None, :]
    out = dem.elevation(lat, lon)
    assert out.shape == (3, 2) and out.dtype == np.float64
    np.testing.assert_allclose(out, 100 + 1000 * (lat - 40) + 500 * (lon + 74), atol=0.6)
    assert np.ndim(dem.elevation(40.5, -73.5)) == 0
    # tile not in the cache (ocean) => 0, mixed with a covered point
    np.testing.assert_allclose(dem.elevation([39.5, 40.5], [-73.5, -73.5]), [0.0, 850.0], atol=0.6)
    # the void reads as 0, never as -32768
    assert dem.elevation(41.0 - 1e-9, -74.0) == pytest.approx(0.0, abs=0.01)
    assert dem.elevation(np.linspace(40, 40.999, 50), -73.99).min() >= 0.0
    assert np.isnan(dem.elevation(np.nan, -73.5))


def test_prefetch_offline(dem):
    assert dem.prefetch((40.2, -73.9, 40.8, -73.1)) == ["N40W074"]


def test_constant_dem():
    d = ConstantDEM(12.5)
    assert d.elevation(40.0, -74.0) == 12.5
    out = d.elevation(np.zeros((3, 1)), np.zeros(4))
    assert out.shape == (3, 4) and np.all(out == 12.5)
    assert np.all(ConstantDEM().elevation([1, 2], [3, 4]) == 0.0)


def test_geoid():
    assert geoid_height(40.75, -74.0) == pytest.approx(-32.7, abs=1.0)  # New York
    assert geoid_height(0.0, 0.0) == pytest.approx(17.2, abs=1.0)
    assert geoid_height(40.0, -105.0) == pytest.approx(geoid_height(40.0, 255.0))
    assert geoid_height(np.zeros((2, 1)), np.zeros(3)).shape == (2, 3)


def test_bathymetry_clamped(tmp_path):
    arr = np.full((N, N), -40, dtype=np.int16)  # offshore tile: depths, not land
    arr[:, N // 2:] = 20
    _write_tile(tmp_path, "N30W080", arr)
    assert DEM(cache_dir=tmp_path, download=False).elevation(30.5, -79.9) == 0.0
    assert DEM(cache_dir=tmp_path, download=False).elevation(30.5, -79.1) == pytest.approx(20.0)
    assert DEM(cache_dir=tmp_path, download=False, clamp_min=None).elevation(30.5, -79.9) == pytest.approx(-40.0)


@pytest.mark.network
def test_real_tile(tmp_path):
    d = DEM(cache_dir=tmp_path)
    # Empire State Building area is ~15 m; High Point NJ (41.3209, -74.6617) is ~550 m
    assert 400 < d.elevation(41.3209, -74.6617) < 560
    assert 0 <= d.elevation(40.7484, -73.9857) < 60
    assert d.elevation(39.5, -70.5) == 0.0  # open Atlantic: no tile
