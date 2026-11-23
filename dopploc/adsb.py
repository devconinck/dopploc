"""ADS-B data layer: adsb.lol globe_history archives -> long-format parquet -> `Track` objects.

Archive layout (verified on v2026.09.08-planes-readsb-prod-0): one tar split into 2 GB parts,
members `./traces/<last 2 hex>/trace_full_<icao>.json`, each gzip-compressed JSON (despite the name)
in readsb trace format (wiedehopf/readsb README-json.md, "trace jsons"):

    {"icao", "r", "t" (ICAO type designator), "desc", "timestamp" (unix s base), "trace": [
       [0 dt_s, 1 lat, 2 lon, 3 alt_baro_ft | "ground" | null, 4 gs_kt, 5 track_deg, 6 flags,
        7 vert_rate_fpm, 8 details | null, 9 source, 10 alt_geom_ft, 11 geom_rate, 12 ias, 13 roll], ...]}

    flags: 1 = stale position, 2 = new leg, 4 = vert rate is geometric, 8 = field 3 is geometric.

Altitude: alt_geom is height above the WGS84 ELLIPSOID, alt_baro is pressure altitude (1013.25 hPa).
We store metres MSL: geometric altitude minus the EGM96 undulation when available; otherwise baro
altitude shifted by the same aircraft's (geometric MSL - baro) offset interpolated in time, or raw
pressure altitude if the aircraft never reports geometric altitude.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import tarfile
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .dem import geoid_height
from .geo import REGIONS
from .types import Track

FT = 0.3048
KT = 0.514444
MAX_GAP_S = 60.0  # a longer silence splits one aircraft into independent legs
MIN_LEG_POINTS = 3
MIN_ALT_M = -500.0  # below this an altitude is a decoding error, not a position
CATEGORIES = ("prop", "jet", "heli", "unknown")
COLUMNS = ("icao", "t", "lat", "lon", "alt", "gs", "track", "type_code", "category")

RELEASE_API = "https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/{tag}"
_TYPES_PATH = Path(__file__).resolve().parent / "data" / "icao_types.json"
_TYPES: dict[str, str] | None = None
_DOC8643 = re.compile(r"^[LSAHGT][1-8C][PTJER]$")
_HEAD_TYPE = re.compile(rb'"t"\s*:\s*"([^"]*)"')


# ------------------------------------------------------------------------------------------
# classification
# ------------------------------------------------------------------------------------------
def _type_table() -> dict[str, str]:
    """ICAO type designator -> Doc 8643 description code (e.g. C172 -> L1P). From tar1090-db."""
    global _TYPES
    if _TYPES is None:
        _TYPES = json.loads(_TYPES_PATH.read_text())
    return _TYPES


def classify_type(type_code: str | None, desc: str | None = None) -> str:
    """"prop" | "jet" | "heli" | "unknown" from an ICAO type designator.

    Uses the Doc 8643 description code (aircraft class / engine count / engine type): helicopters
    => "heli"; engine type J => "jet"; P, T (piston, turboprop) and E (electric) => "prop" (this
    includes gyrocopters and tiltrotors). `desc` may carry a Doc 8643 description code directly
    (e.g. "L2T") and is used when the designator is not in the table; free-text names are ignored.
    """
    code = None
    if type_code:
        code = _type_table().get(type_code.strip().upper())
        if code is not None and code[0] != "H" and not _DOC8643.match(code):
            code = None  # placeholder rows such as ZZZZ -> "---"
    if code is None and desc and _DOC8643.match(desc.strip().upper()):
        code = desc.strip().upper()
    if not code or len(code) != 3:
        return "unknown"
    if code[0] == "H":
        return "heli"
    if code[2] == "J":
        return "jet"
    if code[2] in "PTE":
        return "prop"
    return "unknown"


# ------------------------------------------------------------------------------------------
# download
# ------------------------------------------------------------------------------------------
def download_day(date, dest_dir) -> list[Path]:
    """Download the split tar parts of one day (date = "YYYY-MM-DD" or a date object).

    Streamed and resumable: partial data lives in `<name>.part` and is continued with an HTTP Range
    request; parts already complete are skipped. Returns the part paths in order.
    """
    import requests

    y, m, d = (int(x) for x in str(date)[:10].split("-"))
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    rel = None
    for suffix in ("-planes-readsb-prod-0", "-planes-readsb-prod-0tmp"):
        tag = f"v{y:04d}.{m:02d}.{d:02d}{suffix}"
        r = requests.get(RELEASE_API.format(year=y, tag=tag), timeout=60)
        if r.status_code == 200:
            rel = r.json()
            break
    if rel is None:
        raise FileNotFoundError(f"no adsb.lol globe_history release found for {y:04d}-{m:02d}-{d:02d}")
    assets = sorted((a for a in rel["assets"] if ".tar" in a["name"]), key=lambda a: a["name"])
    out = []
    for a in assets:
        path, size = dest / a["name"], int(a["size"])
        out.append(path)
        if path.exists() and path.stat().st_size == size:
            continue
        part = path.with_name(path.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(a["browser_download_url"], headers=headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                if have and resp.status_code != 206:  # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    t0 = time.time()
                    for chunk in resp.iter_content(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - t0 > 5:
                            t0 = time.time()
                            print(f"[adsb] {a['name']}: {have / 1e6:.0f}/{size / 1e6:.0f} MB", file=sys.stderr)
        if part.stat().st_size != size:
            raise IOError(f"{part}: got {part.stat().st_size} bytes, expected {size}; run again to resume")
        part.replace(path)
    return out


# ------------------------------------------------------------------------------------------
# archive streaming
# ------------------------------------------------------------------------------------------
class _ChainedReader(io.RawIOBase):
    """Read-only file object presenting several files as one concatenated stream."""

    def __init__(self, paths: Iterable[str | Path]):
        self._paths = [Path(p) for p in paths]
        self._i = 0
        self._f = None
        self.bytes_read = 0
        self.total = sum(p.stat().st_size for p in self._paths)

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while True:
            if self._f is None:
                if self._i >= len(self._paths):
                    return 0
                self._f = open(self._paths[self._i], "rb", buffering=0)
                self._i += 1
            n = self._f.readinto(b)
            if n:
                self.bytes_read += n
                return n
            self._f.close()
            self._f = None

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None
        super().close()


def _as_parts(tar_parts) -> list[Path]:
    if isinstance(tar_parts, (str, Path)):
        return [Path(tar_parts)]
    return [Path(p) for p in tar_parts]


def _iter_raw(tar_parts, progress: dict | None = None) -> Iterator[tuple[str, bytes]]:
    """Yield (member name, raw bytes) for every trace file, streaming; nothing touches the disk.

    A truncated archive (e.g. a download still in progress) ends the iteration with a warning.
    """
    chain = _ChainedReader(_as_parts(tar_parts))
    try:
        with tarfile.open(fileobj=io.BufferedReader(chain, 1 << 22), mode="r|") as tf:
            try:
                for m in tf:
                    if not m.isfile() or "trace_full_" not in m.name:
                        continue
                    raw = tf.extractfile(m).read()
                    if len(raw) != m.size:
                        raise EOFError("short member")
                    if progress is not None:
                        progress["bytes"], progress["total"] = chain.bytes_read, chain.total
                    yield m.name, raw
            except (tarfile.ReadError, EOFError, OSError) as e:
                print(f"[adsb] WARNING: archive ended early ({e!r}); results are partial", file=sys.stderr)
    finally:
        chain.close()


def _decode(raw: bytes) -> dict:
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def iter_traces(tar_parts) -> Iterator[dict]:
    """Stream every trace JSON (as a dict) out of the concatenated split tar, without extracting."""
    for name, raw in _iter_raw(tar_parts):
        try:
            yield _decode(raw)
        except (ValueError, OSError, EOFError, zlib.error) as e:
            print(f"[adsb] WARNING: skipping unreadable {name}: {e!r}", file=sys.stderr)


# ------------------------------------------------------------------------------------------
# extraction
# ------------------------------------------------------------------------------------------
def _trace_to_arrays(obj: dict, bbox=None, t_min=None, t_max=None, max_alt_m=6000.0):
    """One trace dict -> (t, lat, lon, alt, gs, track) float arrays of the kept airborne points, or None."""
    trace = obj.get("trace") or []
    if not trace:
        return None
    # field 3 is a number, None or "ground": split it so the numeric columns convert in one go
    pts = [(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[10] if len(p) > 10 else None)
           for p in trace if p[3] != "ground"]
    if not pts:
        return None
    a = np.array(pts, dtype=np.float64)  # None -> NaN
    t = a[:, 0] + float(obj.get("timestamp") or 0.0)
    lat, lon, baro, geom = a[:, 1], a[:, 2], a[:, 3] * FT, a[:, 7] * FT
    keep = np.isfinite(lat) & np.isfinite(lon)
    if bbox is not None:
        keep &= (lat >= bbox[0]) & (lat <= bbox[2]) & (lon >= bbox[1]) & (lon <= bbox[3])
    if t_min is not None:
        keep &= t >= t_min
    if t_max is not None:
        keep &= t <= t_max
    if not keep.any():
        return None  # quick reject: nothing of this aircraft is in the window

    # altitude -> metres MSL
    geom_in_3 = (a[:, 6].astype(np.int64) & 8) > 0  # field 3 is geometric, there is no baro
    geom = np.where(np.isnan(geom) & geom_in_3, baro, geom)
    baro = np.where(geom_in_3, np.nan, baro)
    has_geom = np.isfinite(geom)
    alt = np.full(len(t), np.nan)
    if has_geom.any():
        alt[has_geom] = geom[has_geom] - geoid_height(lat[has_geom], lon[has_geom])
    need = ~has_geom & np.isfinite(baro)
    if need.any():
        both = has_geom & np.isfinite(baro)
        if both.any():  # correct pressure altitude with this aircraft's own geometric offset
            alt[need] = baro[need] + np.interp(t[need], t[both], alt[both] - baro[both])
        else:
            alt[need] = baro[need]
    keep &= np.isfinite(alt) & (alt > MIN_ALT_M)
    if max_alt_m is not None:
        keep &= alt <= max_alt_m
    if not keep.any():
        return None
    order = np.argsort(t[keep], kind="stable")
    cols = (t, lat, lon, alt, a[:, 4] * KT, a[:, 5])
    return tuple(c[keep][order] for c in cols)


def _process_batch(batch, bbox, t_min, t_max, exclude_jets, max_alt_m):
    """Worker: gunzip + parse + filter a batch of raw trace files."""
    out, stats = [], {"files": 0, "bad": 0}
    for name, raw in batch:
        stats["files"] += 1
        try:
            if raw[:2] == b"\x1f\x8b":
                dec = zlib.decompressobj(31)
                head = dec.decompress(raw, 1024)
            else:
                dec, head = None, raw[:1024]
            # the type designator sits in the first bytes: reject jets before parsing megabytes
            cut = head.find(b'"trace"')
            m = _HEAD_TYPE.search(head if cut < 0 else head[:cut])
            type_code = m.group(1).decode("ascii", "replace").strip().upper() if m else ""
            obj = None
            if not (exclude_jets and classify_type(type_code) == "jet"):
                if dec is not None:
                    raw = head + dec.decompress(dec.unconsumed_tail) + dec.flush()
                obj = json.loads(raw)
                type_code = str(obj.get("t") or "").strip().upper()  # authoritative, wherever the key sits
            category = classify_type(type_code)
            stats["seen_" + category] = stats.get("seen_" + category, 0) + 1
            if obj is None or (exclude_jets and category == "jet"):
                continue
            arrays = _trace_to_arrays(obj, bbox, t_min, t_max, max_alt_m)
            if arrays is None:
                continue
            icao = str(obj.get("icao") or name.rsplit("trace_full_", 1)[-1].split(".")[0]).lower()
            out.append((icao, type_code, category) + arrays)
        except (ValueError, OSError, EOFError, zlib.error, IndexError, TypeError, KeyError):
            stats["bad"] += 1
    return out, stats


def _batches(tar_parts, progress, max_bytes=8 << 20, max_files=400):
    batch, size = [], 0
    for item in _iter_raw(tar_parts, progress):
        batch.append(item)
        size += len(item[1])
        if size >= max_bytes or len(batch) >= max_files:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def _write_parquet(records, out_parquet) -> int:
    """records: list of (icao, type_code, category, t, lat, lon, alt, gs, track). Sorted by icao, t."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    records.sort(key=lambda r: r[0])
    n = np.array([len(r[3]) for r in records], dtype=np.int64)

    def cat(i, dtype):
        return np.concatenate([r[i] for r in records]).astype(dtype) if records else np.empty(0, dtype)

    def dict_col(i):
        values = sorted({r[i] for r in records})
        index = {v: k for k, v in enumerate(values)}
        codes = np.repeat(np.array([index[r[i]] for r in records], dtype=np.int32), n)
        return pa.DictionaryArray.from_arrays(pa.array(codes, pa.int32()), pa.array(values, pa.string()))

    table = pa.table({
        "icao": dict_col(0),
        "t": cat(3, np.float64),
        "lat": cat(4, np.float64),
        "lon": cat(5, np.float64),
        "alt": cat(6, np.float32),
        "gs": cat(7, np.float32),
        "track": cat(8, np.float32),
        "type_code": dict_col(1),
        "category": dict_col(2),
    })
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_name(out_parquet.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=1 << 20, use_dictionary=True)
    tmp.replace(out_parquet)
    return table.num_rows


def extract_tracks(tar_parts, out_parquet, bbox=None, t_min=None, t_max=None, exclude_jets=True,
                   max_alt_m=6000.0, workers: int | None = None, progress: bool = True) -> int:
    """One pass over the archive -> long-format parquet (columns `COLUMNS`). Returns the row count.

    Keeps airborne points only, SI units (alt m MSL, gs m/s), points inside bbox=(lat_min, lon_min,
    lat_max, lon_max) and [t_min, t_max] (unix s), at or below max_alt_m; drops known jets when
    exclude_jets. `workers`: processes for gunzip+JSON (default cores-1, capped at 12; 0 = inline).
    """
    import os

    if workers is None:
        workers = max(1, min(12, (os.cpu_count() or 2) - 1))
    args = (bbox, t_min, t_max, exclude_jets, max_alt_m)
    records, stats, prog = [], {}, {"bytes": 0, "total": 1}
    t0 = last = time.time()

    def absorb(result):
        nonlocal last
        out, st = result
        records.extend(out)
        for k, v in st.items():
            stats[k] = stats.get(k, 0) + v
        if progress and time.time() - last > 5:
            last = time.time()
            pts = sum(len(r[3]) for r in out)  # cheap hint only
            print(f"[adsb] {100 * prog['bytes'] / prog['total']:5.1f}%  files={stats.get('files', 0)}  "
                  f"kept aircraft={len(records)}  (+{pts} pts)  {last - t0:.0f}s", file=sys.stderr, flush=True)

    if workers <= 0:
        for batch in _batches(tar_parts, prog):
            absorb(_process_batch(batch, *args))
    else:
        with ProcessPoolExecutor(workers) as pool:
            pending = set()
            for batch in _batches(tar_parts, prog):
                pending.add(pool.submit(_process_batch, batch, *args))
                while len(pending) >= workers * 3:  # back-pressure: bound the raw bytes held in RAM
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for f in done:
                        absorb(f.result())
            for f in pending:
                absorb(f.result())

    rows = _write_parquet(records, out_parquet)
    if progress:
        seen = {k[5:]: v for k, v in sorted(stats.items()) if k.startswith("seen_")}
        print(f"[adsb] done in {time.time() - t0:.0f}s: files={stats.get('files', 0)} unreadable={stats.get('bad', 0)} "
              f"by category={seen} -> kept {len(records)} aircraft, {rows} points -> {out_parquet}",
              file=sys.stderr, flush=True)
    return rows


# ------------------------------------------------------------------------------------------
# reading back
# ------------------------------------------------------------------------------------------
def _filters(bbox=None, t_min=None, t_max=None, categories=None):
    f = []
    if bbox is not None:
        f += [("lat", ">=", bbox[0]), ("lat", "<=", bbox[2]), ("lon", ">=", bbox[1]), ("lon", "<=", bbox[3])]
    if t_min is not None:
        f.append(("t", ">=", float(t_min)))
    if t_max is not None:
        f.append(("t", "<=", float(t_max)))
    if categories is not None:
        f.append(("category", "in", list(categories)))
    return f or None


def subset_tracks(parquet, out_parquet, bbox=None, t_min=None, t_max=None, categories=None) -> int:
    """Filter an extracted parquet by points into a new parquet with the same layout."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, filters=_filters(bbox, t_min, t_max, categories))
    table = table.unify_dictionaries().combine_chunks()
    pq.write_table(table, out_parquet, compression="zstd", row_group_size=1 << 20, use_dictionary=True)
    return table.num_rows


def load_tracks(parquet, bbox=None, t_min=None, t_max=None, categories=None) -> list[Track]:
    """Read a parquet written by `extract_tracks` into `Track` legs.

    Filters apply to points. An aircraft is split into independent legs (same icao) wherever
    consecutive kept points are more than 60 s apart; legs with fewer than 3 points are dropped.
    Every leg has strictly increasing t and NaN-free lat/lon/alt.
    """
    import pyarrow.parquet as pq

    df = pq.read_table(parquet, columns=list(COLUMNS), filters=_filters(bbox, t_min, t_max, categories)).to_pandas()
    if df.empty:
        return []
    df = df[np.isfinite(df[["t", "lat", "lon", "alt"]].to_numpy(np.float64)).all(axis=1)]
    for c in ("icao", "type_code", "category"):
        df[c] = df[c].astype(object)
    df = df.sort_values(["icao", "t"], kind="stable").drop_duplicates(["icao", "t"], keep="first")
    icao = df["icao"].to_numpy()
    t = df["t"].to_numpy(np.float64)
    if len(t) == 0:
        return []
    new_leg = np.r_[True, (icao[1:] != icao[:-1]) | (np.diff(t) > MAX_GAP_S)]
    starts = np.flatnonzero(new_leg)
    ends = np.r_[starts[1:], len(t)]
    lat, lon = df["lat"].to_numpy(np.float64), df["lon"].to_numpy(np.float64)
    alt, gs = df["alt"].to_numpy(np.float64), df["gs"].to_numpy(np.float64)
    type_code, category = df["type_code"].to_numpy(), df["category"].to_numpy()
    tracks = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if e - s < MIN_LEG_POINTS:
            continue
        tracks.append(Track(icao=str(icao[s]).lower(), t=t[s:e].copy(), lat=lat[s:e].copy(), lon=lon[s:e].copy(),
                            alt=alt[s:e].copy(), gs=gs[s:e].copy(), type_code=type_code[s] or None,
                            category=category[s] or "unknown"))
    return tracks


# ------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dopploc.adsb", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_filters(p):
        p.add_argument("--bbox", nargs=4, type=float, metavar=("LAT_MIN", "LON_MIN", "LAT_MAX", "LON_MAX"))
        p.add_argument("--region", choices=sorted(REGIONS), help="named area instead of --bbox")
        p.add_argument("--t-min", type=float, help="unix seconds")
        p.add_argument("--t-max", type=float, help="unix seconds")

    p = sub.add_parser("download", help="download the split tar of one day from adsb.lol globe_history")
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--dest", required=True)

    p = sub.add_parser("extract", help="archive -> parquet")
    p.add_argument("--parts", nargs="+", required=True, help="tar parts in order (.tar.aa .tar.ab ...)")
    p.add_argument("--out", required=True)
    add_filters(p)
    p.add_argument("--include-jets", action="store_true")
    p.add_argument("--max-alt-m", type=float, default=6000.0)
    p.add_argument("--workers", type=int, default=None)

    p = sub.add_parser("subset", help="parquet -> filtered parquet")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    add_filters(p)

    a = ap.parse_args(argv)
    if getattr(a, "region", None) and not a.bbox:
        a.bbox = REGIONS[a.region]
    if a.cmd == "download":
        for path in download_day(a.date, a.dest):
            print(path)
    elif a.cmd == "extract":
        n = extract_tracks(a.parts, a.out, bbox=a.bbox, t_min=a.t_min, t_max=a.t_max,
                           exclude_jets=not a.include_jets, max_alt_m=a.max_alt_m, workers=a.workers)
        print(n)
    elif a.cmd == "subset":
        print(subset_tracks(a.inp, a.out, bbox=a.bbox, t_min=a.t_min, t_max=a.t_max))
    return 0


if __name__ == "__main__":
    sys.exit(main())
