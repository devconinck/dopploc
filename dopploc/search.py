"""Stage 1: coarse candidate search on a global lat/lon lattice.

Lattice (grid_m, default 200 m): row i is at lat = i * dlat with dlat = grid_m / (metres per degree
latitude); in row i, column j is at lon = j * dlon_i with dlon_i = dlat / cos(lat_i), so cells are
grid_m apart in both directions and every physical point has ONE key (i, j) whatever track or tile
produced it. See `lattice_index` / `lattice_latlon` / `lattice_key`.

The full grid is never materialised. Work is done per spatial tile (tile_cells x tile_cells cells):
  1. stamp the corridor (horizontal distance <= d_max) of all speed-matching track nodes into a
     boolean raster and look up terrain elevation for the flagged cells only;
  2. per event and per track node interval [k, k+1], enumerate just the lattice cells whose CPA
     falls inside that interval (cells between the two planes normal to the velocity at k and k+1)
     and test them exactly in 3-D: g(t) = (P(t) - cell) . V(t) changes sign from - to +.
     That yields one hit per (cell, pass) with exact CPA time, slant range and speed;
  3. join event-1 hits with event-2 hits on the cell and apply the delayed-CPA offset test;
  4. silence filter on the survivors.
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit, prange

from .geo import _A, _E2, metres_per_degree
from .physics import MODEL_DT, cpa_root, resample
from .types import SPEED_OF_SOUND, EventMeasurement, Track

_MLAT = float(metres_per_degree(0.0)[0])
TWO_EVENT_COLUMNS = ["lat", "lon", "elev", "icao1", "icao2", "tcpa1", "tcpa2", "d1", "d2", "v1", "v2",
                     "trk1", "trk2", "cell"]
ONE_EVENT_COLUMNS = ["lat", "lon", "elev", "icao1", "tcpa1", "d1", "v1", "trk1", "cell"]


# --------------------------------------------------------------------------------------------
# Lattice
# --------------------------------------------------------------------------------------------
def lattice_latlon(i, j, grid_m: float = 200.0):
    """Lattice indices -> (lat, lon) degrees."""
    dlat = grid_m / _MLAT
    lat = np.asarray(i) * dlat
    return lat, np.asarray(j) * (dlat / np.cos(np.radians(lat)))


def lattice_index(lat, lon, grid_m: float = 200.0):
    """(lat, lon) degrees -> indices (i, j) of the nearest lattice cell."""
    dlat = grid_m / _MLAT
    i = np.rint(np.asarray(lat) / dlat).astype(np.int64)
    j = np.rint(np.asarray(lon) / (dlat / np.cos(np.radians(i * dlat)))).astype(np.int64)
    return i, j


def lattice_key(i, j):
    """Pack (i, j) into one int64 key (the `cell` column of candidate tables)."""
    return np.asarray(i, dtype=np.int64) * (1 << 32) + (np.asarray(j, dtype=np.int64) + (1 << 31))


# --------------------------------------------------------------------------------------------
# Concatenated track nodes
# --------------------------------------------------------------------------------------------
@dataclass
class Nodes:
    """All track models concatenated. Track `ti` (position in the input list) owns nodes
    off[ti]:off[ti+1] (possibly none). `ok[k]` says interval [k, k+1] is usable."""

    off: np.ndarray
    P: np.ndarray
    V: np.ndarray
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    enu: np.ndarray
    spd: np.ndarray
    ok: np.ndarray
    box: np.ndarray  # (ntracks, 4) lat_min, lon_min, lat_max, lon_max of the nodes (NaN if none)
    dt: float = MODEL_DT


def build_nodes(tracks: Sequence[Track], bbox=None, pad_m: float = 0.0, only: Sequence[int] | None = None) -> Nodes:
    """Resample tracks to uniform nodes. With `bbox` each track is cut to the span of raw points
    inside bbox + pad. `only` restricts the work to those track indices (others get no nodes)."""
    n = len(tracks)
    models = [None] * n
    todo = range(n) if only is None else only
    if bbox is not None:
        pad_lat = pad_m / _MLAT
        pad_lon = pad_lat / max(math.cos(math.radians(max(abs(bbox[0]), abs(bbox[2])))), 0.05)
    for ti in todo:
        tr = tracks[ti]
        i0, i1 = 0, None
        if bbox is not None:
            inside = np.flatnonzero(
                (tr.lat >= bbox[0] - pad_lat) & (tr.lat <= bbox[2] + pad_lat)
                & (tr.lon >= bbox[1] - pad_lon) & (tr.lon <= bbox[3] + pad_lon)
            )
            if len(inside) == 0:
                continue
            i0, i1 = max(int(inside[0]) - 1, 0), int(inside[-1]) + 2
        models[ti] = resample(tr, i0=i0, i1=i1)
    counts = np.array([0 if m is None else m.n for m in models], dtype=np.int64)
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    total = int(off[-1])
    P, V = np.empty((total, 3)), np.empty((total, 3))
    t, lat, lon = np.empty(total), np.empty(total), np.empty(total)
    alt, spd = np.empty(total, np.float32), np.empty(total, np.float32)
    enu = np.empty((total, 3), np.float32)
    ok = np.zeros(total, np.uint8)
    box = np.full((n, 4), np.nan)
    for ti, m in enumerate(models):
        if m is None:
            continue
        a, b = off[ti], off[ti + 1]
        P[a:b], V[a:b], t[a:b] = m.P, m.V, m.t
        lat[a:b], lon[a:b], alt[a:b], enu[a:b], spd[a:b] = m.lat, m.lon, m.alt, m.enu, m.speed
        ok[a:b - 1] = m.ok
        box[ti] = m.lat.min(), m.lon.min(), m.lat.max(), m.lon.max()
        models[ti] = None
    return Nodes(off, P, V, t, lat, lon, alt, enu, spd, ok, box)


# --------------------------------------------------------------------------------------------
# Tiles
# --------------------------------------------------------------------------------------------
@dataclass
class _Tile:
    i0: int
    joff: np.ndarray  # (ni,) first column index of each row
    ncol: np.ndarray  # (ni,) number of cells of each row
    rows: np.ndarray  # (ni, 4): sin(lat), cos(lat), prime-vertical radius N, dlon [deg]
    lat0: float
    lat1: float
    lon0: float
    lon1: float

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.joff), int(self.ncol.max())


def _tiles(bbox, grid_m: float, tile_cells: int):
    lat_min, lon_min, lat_max, lon_max = bbox
    dlat = grid_m / _MLAT
    i_lo, i_hi = math.ceil(lat_min / dlat), math.floor(lat_max / dlat)
    for ia in range(i_lo, i_hi + 1, tile_cells):
        ii = np.arange(ia, min(ia + tile_cells, i_hi + 1))
        lat = np.radians(ii * dlat)
        sl, cl = np.sin(lat), np.cos(lat)
        dlon = dlat / cl
        rows = np.stack([sl, cl, _A / np.sqrt(1.0 - _E2 * sl * sl), dlon], axis=1)
        width = tile_cells * float(dlon.min())
        n_lon = max(1, math.ceil((lon_max - lon_min) / width))
        for m in range(n_lon):
            la = lon_min + m * width
            lb = lon_min + (m + 1) * width if m < n_lon - 1 else np.nextafter(lon_max, np.inf)
            joff = np.ceil(la / dlon).astype(np.int64)
            ncol = np.maximum(np.ceil(lb / dlon).astype(np.int64) - joff, 0)
            if ncol.max() > 0:
                yield _Tile(int(ia), joff, ncol, rows, float(ii[0] * dlat), float(ii[-1] * dlat), la, min(lb, lon_max))


# --------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------
@njit(cache=True, parallel=True)
def _stamp(tix, off, lat, lon, spd, tn, dt, vlo, vhi, tlo, thi, radius, spacing, box,
           i0, joff, ncol, rows, dlat, mlat, flags):
    """Flag every tile cell within `radius` (horizontal) of a speed-matching node. Nodes are
    stamped every `spacing` metres of path; `radius` already includes that slack."""
    ni = flags.shape[0]
    for q in prange(len(tix)):
        ti = tix[q]
        acc = np.inf
        for k in range(off[ti], off[ti + 1]):
            la, lo = lat[k], lon[k]
            if (spd[k] < vlo or spd[k] > vhi or tn[k] < tlo or tn[k] > thi
                    or la < box[0] or la > box[2] or lo < box[1] or lo > box[3]):
                acc = np.inf
                continue
            acc += spd[k] * dt
            if acc < spacing:
                continue
            acc = 0.0
            ia = max(int(math.ceil((la - radius / mlat) / dlat)), i0)
            ib = min(int(math.floor((la + radius / mlat) / dlat)), i0 + ni - 1)
            for i in range(ia, ib + 1):
                r = i - i0
                y = (i * dlat - la) * mlat
                w = math.sqrt(max(radius * radius - y * y, 0.0)) / (mlat * rows[r, 1])
                ja = max(int(math.ceil((lo - w) / rows[r, 3])), joff[r])
                jb = min(int(math.floor((lo + w) / rows[r, 3])), joff[r] + ncol[r] - 1)
                for j in range(ja, jb + 1):
                    flags[r, j - joff[r]] = 1


@njit(cache=True, nogil=True)
def _hits(tix, q0, k0, off, P, V, tn, lat, lon, alt, enu, spd, ok, dt,
          i0, joff, ncol, rows, flags, elev, dlat, mlat, hmin, hmax, box,
          vmin, vmax, dmin, dmax, tlo, thi, c,
          o_cell, o_trk, o_t, o_d, o_v):
    """Emit (cell, track, delayed CPA time, slant, speed) for every pass of tracks tix[q0:] over a
    flagged cell that satisfies the speed / distance / time ranges. Resumable: returns
    (n_written, q, k); if q < len(tix) the buffers were full and the call must be repeated
    with (q0, k0) = (q, k)."""
    cap = len(o_cell)
    n = 0
    ni, width = flags.shape
    R = dmax
    slack = 10.0 + 2e-6 * R * R  # flat-earth / meridian-convergence slack of the 2-D pre-selection
    for q in range(q0, len(tix)):
        ti = tix[q]
        a, b = off[ti], off[ti + 1]
        ks = max(a, k0) if q == q0 else a
        for k in range(ks, b - 1):
            if not ok[k]:
                continue
            s0, s1 = spd[k], spd[k + 1]
            if max(s0, s1) < vmin or min(s0, s1) > vmax:
                continue
            la, lo = lat[k], lon[k]
            if la < box[0] or la > box[2] or lo < box[1] or lo > box[3]:
                continue
            if tn[k] > thi or tn[k + 1] + dmax / c < tlo:
                continue
            vh0 = math.hypot(enu[k, 0], enu[k, 1])
            vh1 = math.hypot(enu[k + 1, 0], enu[k + 1, 1])
            if vh0 < 1.0 or vh1 < 1.0:
                continue
            e0, n0 = enu[k, 0] / vh0, enu[k, 1] / vh0
            e1, n1 = enu[k + 1, 0] / vh1, enu[k + 1, 1] / vh1
            de = (lon[k + 1] - lo) * mlat * math.cos(math.radians(la))
            dn = (lat[k + 1] - la) * mlat
            # along-track shift of the two bounding planes caused by climb/descent, for any terrain height
            za, zb = (alt[k] - hmin) * enu[k, 2] / vh0, (alt[k] - hmax) * enu[k, 2] / vh0
            c1 = min(za, zb) - slack
            za, zb = (alt[k + 1] - hmin) * enu[k + 1, 2] / vh1, (alt[k + 1] - hmax) * enu[k + 1, 2] / vh1
            c2 = max(za, zb) + slack
            ia = max(int(math.ceil((la + (min(0.0, dn) - R) / mlat) / dlat)), i0)
            ib = min(int(math.floor((la + (max(0.0, dn) + R) / mlat) / dlat)), i0 + ni - 1)
            n_start = n
            for i in range(ia, ib + 1):
                r = i - i0
                if ncol[r] == 0:
                    continue
                y = (i * dlat - la) * mlat
                xlo, xhi = min(0.0, de) - R, max(0.0, de) + R
                # plane through node k: cell must be ahead      e0*x + n0*y > c1
                bq = y * n0 - c1
                if abs(e0) < 1e-9:
                    if bq <= 0.0:
                        continue
                elif e0 > 0.0:
                    xlo = max(xlo, -bq / e0)
                else:
                    xhi = min(xhi, -bq / e0)
                # plane through node k+1: cell must be behind   e1*(x-de) + n1*(y-dn) <= c2
                rhs = c2 + e1 * de - n1 * (y - dn)
                if abs(e1) < 1e-9:
                    if rhs < 0.0:
                        continue
                elif e1 > 0.0:
                    xhi = min(xhi, rhs / e1)
                else:
                    xlo = max(xlo, rhs / e1)
                if xlo > xhi:
                    continue
                mlon = mlat * rows[r, 1]
                dl = rows[r, 3]
                ja = max(int(math.ceil((lo + xlo / mlon) / dl)), joff[r])
                jb = min(int(math.floor((lo + xhi / mlon) / dl)), joff[r] + ncol[r] - 1)
                for j in range(ja, jb + 1):
                    cc = j - joff[r]
                    if flags[r, cc] == 0:
                        continue
                    h = elev[r, cc]
                    if math.isnan(h):
                        continue
                    lam = math.radians(j * dl)
                    rr = (rows[r, 2] + h) * rows[r, 1]
                    ox, oy = rr * math.cos(lam), rr * math.sin(lam)
                    oz = (rows[r, 2] * (1.0 - _E2) + h) * rows[r, 0]
                    g0 = (P[k, 0] - ox) * V[k, 0] + (P[k, 1] - oy) * V[k, 1] + (P[k, 2] - oz) * V[k, 2]
                    if g0 >= 0.0:
                        continue
                    g1 = ((P[k + 1, 0] - ox) * V[k + 1, 0] + (P[k + 1, 1] - oy) * V[k + 1, 1]
                          + (P[k + 1, 2] - oz) * V[k + 1, 2])
                    if g1 < 0.0:
                        continue
                    u, slant, speed = cpa_root(P, V, k, dt, ox, oy, oz, g0, g1)
                    if slant < dmin or slant > dmax or speed < vmin or speed > vmax:
                        continue
                    td = tn[k] + u * dt + slant / c
                    if td < tlo or td > thi:
                        continue
                    if n >= cap:
                        return n_start, q, k
                    o_cell[n] = r * width + cc
                    o_trk[n] = ti
                    o_t[n] = td
                    o_d[n] = slant
                    o_v[n] = speed
                    n += 1
    return n, len(tix), 0


@njit(cache=True)
def _join(c1, t1, k1, a1, c2, t2, k2, a2, delta, tol, allow_same, out_a, out_b):
    """Pairs (hit of event 1, hit of event 2) on the same cell with t2 - t1 = delta +/- tol.
    Inputs sorted by (cell, t). Returns the pair count; fills out_a/out_b up to their length."""
    n = 0
    p = 0
    n2 = len(c2)
    for i in range(len(c1)):
        lo = t1[i] + delta - tol
        while p < n2 and (c2[p] < c1[i] or (c2[p] == c1[i] and t2[p] < lo)):
            p += 1
        q = p
        hi = t1[i] + delta + tol
        while q < n2 and c2[q] == c1[i] and t2[q] <= hi:
            same_pass = k2[q] == k1[i] and abs(t2[q] - t1[i]) < 1.0
            if not same_pass and (allow_same or a2[q] != a1[i]):
                if n < len(out_a):
                    out_a[n] = i
                    out_b[n] = q
                n += 1
            q += 1
    return n


@njit(cache=True)
def _quiet(lo, hi, cdt, trk, tcpa, ht, htrk, quiet, tau):
    """keep[i] = no foreign hit of candidate i's cell falls inside a (shrunk) quiet interval."""
    keep = np.ones(len(lo), dtype=np.bool_)
    for i in range(len(lo)):
        for h in range(lo[i], hi[i]):
            own = False
            for e in range(trk.shape[1]):
                if htrk[h] == trk[i, e] and abs(ht[h] - tcpa[i, e]) < 2.0:
                    own = True
            if own:
                continue
            ta = ht[h] - cdt[i]
            for m in range(quiet.shape[0]):
                if quiet[m, 0] + tau <= ta <= quiet[m, 1] - tau:
                    keep[i] = False
            if not keep[i]:
                break
    return keep


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------
_BUF = 1 << 18


def _collect_hits(pool, workers, nodes: Nodes, tix, tile: _Tile, flags, elev, grid_m, hmin, hmax, box,
                  vmin, vmax, dmin, dmax, tlo, thi, c):
    """Run `_hits` over `tix` on the thread pool. Returns (cell, trk, t, d, v) arrays."""
    if len(tix) == 0:
        return (np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0), np.empty(0, np.float32),
                np.empty(0, np.float32))
    load = np.cumsum(nodes.off[tix + 1] - nodes.off[tix])
    n_blocks = min(len(tix), 4 * workers)
    cuts = np.unique(np.searchsorted(load, np.linspace(0, load[-1], n_blocks + 1)[1:-1]))
    blocks = [b for b in np.split(tix, cuts) if len(b)]
    dlat = grid_m / _MLAT

    def run(block):
        bufs = (np.empty(_BUF, np.int64), np.empty(_BUF, np.int32), np.empty(_BUF), np.empty(_BUF, np.float32),
                np.empty(_BUF, np.float32))
        chunks, q, k = [], 0, 0
        while q < len(block):
            n, q, k = _hits(block, q, k, nodes.off, nodes.P, nodes.V, nodes.t, nodes.lat, nodes.lon, nodes.alt,
                            nodes.enu, nodes.spd, nodes.ok, nodes.dt, tile.i0, tile.joff, tile.ncol, tile.rows,
                            flags, elev, dlat, _MLAT, hmin, hmax, box, vmin, vmax, dmin, dmax, tlo, thi, c, *bufs)
            chunks.append(tuple(b[:n].copy() for b in bufs))
        return chunks

    chunks = [ch for res in pool.map(run, blocks) for ch in res]
    return tuple(np.concatenate([ch[m] for ch in chunks]) for m in range(5))


def _sorted_by_cell_time(h):
    order = np.lexsort((h[2], h[0]))
    return tuple(x[order] for x in h)


def find_candidates(
    tracks: Sequence[Track],
    events: Sequence[EventMeasurement],
    dem,
    bbox: tuple[float, float, float, float],
    *,
    t_rec_start: float | None = None,
    t_rec_tol: float | None = None,
    grid_m: float = 200.0,
    offset_tol: float | None = None,
    quiet_intervals: Sequence[tuple[float, float]] = (),
    silence_radius_m: float = 1500.0,
    max_range_m: float = 10000.0,
    c: float = SPEED_OF_SOUND,
    progress: bool = False,
    allow_same_aircraft: bool = False,
    tile_cells: int = 1024,
) -> pd.DataFrame:
    """Coarse search for ground points consistent with one or two measured flyovers.

    bbox = (lat_min, lon_min, lat_max, lon_max). Two events: a point needs a pass A matching event 1
    and a pass B of a different aircraft matching event 2 with delayedCPA_B - delayedCPA_A =
    (ev2.t_cpa - ev1.t_cpa) +/- offset_tol (default: sum of the events' t_cpa_tol). One event:
    `t_rec_start` (unix s of audio t=0) is required. Whenever `t_rec_start` is given, each event's
    delayed CPA must lie within t_rec_start + ev.t_cpa +/- (t_rec_tol + ev.t_cpa_tol).
    `quiet_intervals`: audio (t0, t1) spans with no flyover; a point is dropped if any other non-jet
    track has a delayed CPA within `silence_radius_m` inside such a span (shrunk by event 1's
    t_cpa_tol on both sides to stay conservative).

    Returns one row per (cell, pass A[, pass B]); columns `TWO_EVENT_COLUMNS` / `ONE_EVENT_COLUMNS`.
    `trk1`/`trk2` are positions in `tracks`; `cell` is the lattice key.
    """
    ne = len(events)
    if ne not in (1, 2):
        raise ValueError("find_candidates needs one or two events")
    if ne == 1 and t_rec_start is None:
        raise ValueError("single-event mode needs t_rec_start")
    columns = TWO_EVENT_COLUMNS if ne == 2 else ONE_EVENT_COLUMNS
    dmax = [min(ev.d_max, max_range_m) for ev in events]
    r_max = max(dmax)
    quiet = np.asarray(quiet_intervals, dtype=np.float64).reshape(-1, 2)
    pad = max(r_max, silence_radius_m if len(quiet) else 0.0)
    win = []
    for ev in events:
        if t_rec_start is None:
            win.append((-np.inf, np.inf))
        else:
            tol = (t_rec_tol or 0.0) + ev.t_cpa_tol
            win.append((t_rec_start + ev.t_cpa - tol, t_rec_start + ev.t_cpa + tol))
    if ne == 2:
        delta = events[1].t_cpa - events[0].t_cpa
        tol_off = events[0].t_cpa_tol + events[1].t_cpa_tol if offset_tol is None else offset_tol

    nodes = build_nodes(tracks, bbox, pad_m=pad + 2000.0)
    not_jet = np.array([tr.category != "jet" for tr in tracks], dtype=bool)
    icao_names = np.array([tr.icao for tr in tracks], dtype=object)
    icao_id = np.unique(icao_names.astype(str), return_inverse=True)[1].astype(np.int32) if len(tracks) else np.empty(0, np.int32)
    dlat = grid_m / _MLAT
    v_lo, v_hi = min(ev.v_min for ev in events) - 5.0, max(ev.v_max for ev in events) + 5.0
    t_lo, t_hi = min(w[0] for w in win) - r_max / c - 2.0, max(w[1] for w in win) + 2.0
    spacing = max(grid_m / 2, r_max / 4)
    radius = r_max + spacing + v_hi * nodes.dt + grid_m
    workers = os.cpu_count() or 4
    parts: list[pd.DataFrame] = []
    tiles = list(_tiles(bbox, grid_m, tile_cells))
    with ThreadPoolExecutor(workers) as pool:
        for n_tile, tile in enumerate(tiles):
            pad_lat = (pad + 500.0) / _MLAT
            pad_lon = pad_lat / max(float(tile.rows[:, 1].min()), 0.05)
            box = np.array([tile.lat0 - pad_lat, tile.lon0 - pad_lon, tile.lat1 + pad_lat, tile.lon1 + pad_lon])
            tix = np.flatnonzero((nodes.box[:, 2] >= box[0]) & (nodes.box[:, 0] <= box[2])
                                 & (nodes.box[:, 3] >= box[1]) & (nodes.box[:, 1] <= box[3]))
            if len(tix) == 0:
                continue
            flags = np.zeros(tile.shape, dtype=np.uint8)
            _stamp(tix, nodes.off, nodes.lat, nodes.lon, nodes.spd, nodes.t, nodes.dt, v_lo, v_hi, t_lo, t_hi,
                   radius, spacing, box, tile.i0, tile.joff, tile.ncol, tile.rows, dlat, _MLAT, flags)
            rr, cc = np.nonzero(flags)
            if len(rr) == 0:
                continue
            lat_c, lon_c = lattice_latlon(rr + tile.i0, cc + tile.joff[rr], grid_m)
            elev = np.full(tile.shape, np.nan, dtype=np.float32)
            elev[rr, cc] = np.asarray(dem.elevation(lat_c, lon_c), dtype=np.float32)
            if not np.isfinite(elev[rr, cc]).any():
                continue
            hmin, hmax = float(np.nanmin(elev[rr, cc])), float(np.nanmax(elev[rr, cc]))
            del rr, cc, lat_c, lon_c
            common = (pool, workers, nodes, tix, tile, flags, elev, grid_m, hmin, hmax, box)
            hits = [_collect_hits(*common, ev.v_min, ev.v_max, ev.d_min, dmax[e], win[e][0], win[e][1], c)
                    for e, ev in enumerate(events)]
            if ne == 2:
                h1, h2 = _sorted_by_cell_time(hits[0]), _sorted_by_cell_time(hits[1])
                args = (h1[0], h1[2], h1[1], icao_id[h1[1]], h2[0], h2[2], h2[1], icao_id[h2[1]],
                        delta, tol_off, allow_same_aircraft)
                n_pairs = _join(*args, np.empty(0, np.int64), np.empty(0, np.int64))
                ia, ib = np.empty(n_pairs, np.int64), np.empty(n_pairs, np.int64)
                _join(*args, ia, ib)
                cell = h1[0][ia]
                trk = np.stack([h1[1][ia], h2[1][ib]], axis=1).astype(np.int64)
                tcpa = np.stack([h1[2][ia], h2[2][ib]], axis=1)
                dd = np.stack([h1[3][ia], h2[3][ib]], axis=1)
                vv = np.stack([h1[4][ia], h2[4][ib]], axis=1)
                del h1, h2
            else:
                h = hits[0]
                cell, trk, tcpa = h[0], h[1].astype(np.int64)[:, None], h[2][:, None]
                dd, vv = h[3][:, None], h[4][:, None]
            n_before = len(cell)
            if len(quiet) and len(cell):
                cdt = tcpa[:, 0] - events[0].t_cpa
                mask = np.zeros(tile.shape, dtype=np.uint8)
                mask.ravel()[cell] = 1
                sh = _collect_hits(pool, workers, nodes, tix[not_jet[tix]], tile, mask, elev, grid_m, hmin, hmax,
                                   box, 0.0, 1e9, 0.0, silence_radius_m,
                                   float(cdt.min() + quiet[:, 0].min()), float(cdt.max() + quiet[:, 1].max()), c)
                order = np.argsort(sh[0], kind="stable")
                hc = sh[0][order]
                keep = _quiet(np.searchsorted(hc, cell, "left"), np.searchsorted(hc, cell, "right"), cdt, trk, tcpa,
                              sh[2][order], sh[1][order].astype(np.int64), quiet, float(events[0].t_cpa_tol))
                cell, trk, tcpa, dd, vv = cell[keep], trk[keep], tcpa[keep], dd[keep], vv[keep]
            if progress:
                print(f"[search] tile {n_tile + 1}/{len(tiles)}: {len(tix)} tracks, "
                      f"hits {[len(h[0]) for h in hits]}, candidates {n_before} -> {len(cell)}",
                      file=sys.stderr, flush=True)
            if len(cell) == 0:
                continue
            r, cidx = np.divmod(cell, tile.shape[1])
            li, lj = r + tile.i0, cidx + tile.joff[r]
            lat_c, lon_c = lattice_latlon(li, lj, grid_m)
            data = {"lat": lat_c, "lon": lon_c, "elev": elev[r, cidx].astype(np.float64)}
            for e in range(ne):
                s = str(e + 1)
                data["icao" + s], data["tcpa" + s] = icao_names[trk[:, e]], tcpa[:, e]
                data["d" + s], data["v" + s] = dd[:, e].astype(np.float64), vv[:, e].astype(np.float64)
                data["trk" + s] = trk[:, e]
            data["cell"] = lattice_key(li, lj)
            parts.append(pd.DataFrame(data)[columns])
    if not parts:
        return pd.DataFrame({col: [] for col in columns})
    return pd.concat(parts, ignore_index=True)
