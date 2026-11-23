"""Terrain elevation (metres MSL) and geoid undulation.

`DEM` serves SRTM 1-arcsec "skadi" HGT tiles from the public AWS Terrain Tiles bucket, downloaded
lazily and cached on disk. `ConstantDEM` is the offline stand-in used by tests and simulation.
`geoid_height` gives the EGM96 undulation (vendored 1-degree grid) so that ADS-B geometric altitudes
(WGS84 ellipsoid) can be converted to MSL, the datum of the DEM.
"""
from __future__ import annotations

import gzip
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

SKADI_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{band}/{name}.hgt.gz"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "dem"
_VOID = -32768
_MIN_VALID = -500.0  # anything lower is treated as a void (lowest land on Earth is about -430 m)

_GEOID: np.ndarray | None = None


def geoid_height(lat, lon) -> np.ndarray:
    """EGM96 geoid undulation N in metres (broadcasts). h_ellipsoid = H_msl + N.

    Bilinear on a 1-degree grid subsampled from the EGM96 15' grid; good to about 1 m except
    over the steepest geoid gradients.
    """
    global _GEOID
    if _GEOID is None:
        g = np.load(Path(__file__).resolve().parent / "data" / "egm96_1deg.npy")
        _GEOID = g.astype(np.float64) / 100.0  # [lat -90..90, lon 0..360], cm -> m
    lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
    y = np.clip(lat + 90.0, 0.0, 180.0)
    x = np.mod(lon, 360.0)
    return _bilinear(_GEOID, y, x)


def _bilinear(grid: np.ndarray, r, c) -> np.ndarray:
    """Bilinear sample of `grid` at fractional (row, col); indices are clamped to the grid."""
    nr, nc = grid.shape
    r = np.clip(r, 0.0, nr - 1.0)
    c = np.clip(c, 0.0, nc - 1.0)
    r0 = np.minimum(r.astype(np.intp), nr - 2)
    c0 = np.minimum(c.astype(np.intp), nc - 2)
    fr, fc = r - r0, c - c0
    top = grid[r0, c0] * (1 - fc) + grid[r0, c0 + 1] * fc
    bot = grid[r0 + 1, c0] * (1 - fc) + grid[r0 + 1, c0 + 1] * fc
    return top * (1 - fr) + bot * fr


def tile_name(lat_floor: int, lon_floor: int) -> str:
    """Skadi tile name for the 1x1 degree cell whose SW corner is (lat_floor, lon_floor)."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}{ew}{abs(lon_floor):03d}"


class ConstantDEM:
    """Flat terrain at a fixed elevation. Same interface as `DEM`, no I/O."""

    def __init__(self, elev: float = 0.0):
        self.elev = float(elev)

    def elevation(self, lat, lon) -> np.ndarray:
        shape = np.broadcast(np.asarray(lat), np.asarray(lon)).shape
        return np.full(shape, self.elev, dtype=np.float64)


class DEM:
    """SRTM elevation in metres MSL. Missing tiles (ocean) and voids read as 0 m.

    The skadi tiles carry bathymetry offshore (negative depths), so samples below `clamp_min`
    (default 0 = sea level) are raised to it before interpolation. Pass clamp_min=None to keep
    genuine below-sea-level land (Death Valley, Salton Sea).
    """

    def __init__(self, cache_dir: str | Path | None = None, download: bool = True, max_tiles: int = 64,
                 timeout: float = 60.0, clamp_min: float | None = 0.0):
        self.clamp_min = clamp_min
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
        self.download = download
        self.max_tiles = max_tiles
        self.timeout = timeout
        self._tiles: OrderedDict[str, np.ndarray | None] = OrderedDict()

    # -- tiles -----------------------------------------------------------------------------
    def _fetch(self, name: str, path: Path) -> bool:
        """Download one tile. Returns False (and leaves a marker) when the tile does not exist."""
        import requests

        url = SKADI_URL.format(band=name[:3], name=name)
        r = requests.get(url, timeout=self.timeout)
        if r.status_code in (403, 404):  # S3 answers 403/404 for absent keys => ocean
            path.with_name(name + ".missing").touch()
            return False
        r.raise_for_status()
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return True

    def _load(self, name: str) -> np.ndarray | None:
        if name in self._tiles:
            self._tiles.move_to_end(name)
            return self._tiles[name]
        path = self.cache_dir / f"{name}.hgt.gz"
        tile = None
        if not path.exists() and self.download and not path.with_name(name + ".missing").exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._fetch(name, path)
            except Exception as e:  # network trouble: do not cache the failure, do not crash a search
                print(f"[dem] WARNING: could not fetch {name}: {e}; using 0 m", file=sys.stderr)
                return None
        if path.exists():
            raw = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=">i2")
            n = int(round(np.sqrt(raw.size)))
            if n * n != raw.size:
                raise ValueError(f"{path}: unexpected HGT size {raw.size}")
            tile = raw.reshape(n, n).astype(np.float32)  # row 0 = north edge, col 0 = west edge
            tile[tile < _MIN_VALID] = 0.0  # voids (-32768) and garbage
            if self.clamp_min is not None:
                np.maximum(tile, self.clamp_min, out=tile)
        self._tiles[name] = tile
        while len(self._tiles) > self.max_tiles:
            self._tiles.popitem(last=False)
        return tile

    def prefetch(self, bbox) -> list[str]:
        """Make sure all tiles touching bbox=(lat_min, lon_min, lat_max, lon_max) are cached on disk."""
        lat_min, lon_min, lat_max, lon_max = bbox
        names = []
        for la in range(int(np.floor(lat_min)), int(np.floor(lat_max)) + 1):
            for lo in range(int(np.floor(lon_min)), int(np.floor(lon_max)) + 1):
                name = tile_name(la, lo)
                self._load(name)
                names.append(name)
        return names

    # -- queries ---------------------------------------------------------------------------
    def elevation(self, lat, lon) -> np.ndarray:
        """Terrain elevation (m MSL) at lat/lon in degrees. Vectorised, broadcasts, bilinear."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
        out = np.zeros(lat.shape, dtype=np.float64)
        flat, flon, fout = lat.ravel(), lon.ravel(), out.reshape(-1)
        ok = np.isfinite(flat) & np.isfinite(flon)
        la0 = np.floor(np.where(ok, flat, 0.0)).astype(np.int64)
        lo0 = np.floor(np.where(ok, flon, 0.0)).astype(np.int64)
        key = (la0 + 90) * 1000 + (lo0 + 180)
        for k in np.unique(key[ok]):
            sel = ok & (key == k)
            la, lo = int(k // 1000 - 90), int(k % 1000 - 180)
            tile = self._load(tile_name(la, lo))
            if tile is None:
                continue  # ocean / unavailable => 0
            n = tile.shape[0]
            r = (la + 1 - flat[sel]) * (n - 1)
            c = (flon[sel] - lo) * (n - 1)
            fout[sel] = _bilinear(tile, r, c)
        fout[~ok] = np.nan
        return out
