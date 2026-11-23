"""Synthetic ground-truth world: ADS-B-like tracks plus the audio a hidden microphone would record.

Independent of the rest of the pipeline on purpose (only `types` and `geo` are imported), so it can
validate the other modules end-to-end.

Audio is synthesised by the FORWARD method from a dense (10 Hz) truth trajectory: for emission
times t_e the arrival time is t_a = t_e + r(t_e)/c; that monotonic map is inverted on the audio
sample grid and the received phase of harmonic k is 2*pi*k*f0*t_e(t_a). This is the exact
retarded-time Doppler shift, f_heard = f0 * c / (c + v_r(t_e)), with no approximation.

Level convention: `snr_db` is the power of the fundamental of a nominal prop at 1 km slant range
relative to the background-noise power in a 1 Hz band at 100 Hz.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy.interpolate import CubicSpline
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, lfilter

from .geo import lla_to_ecef, metres_per_degree
from .types import SPEED_OF_SOUND, Track

TRUTH_DT = 0.1  # s, dense truth sampling (10 Hz)
FT = 0.3048
KT = 0.514444
DEFAULT_SNR_DB = 18.0
DEFAULT_BBOX = (50.30, 3.40, 51.65, 5.55)  # ~150 x 150 km
SILENCE_RADIUS_M = 5000.0
AUDIBLE_RANGE_M = 10000.0
_WGS_A = 6378137.0
_WGS_E2 = 6.69437999014e-3

# type_code: (v_min, v_max [m/s], alt_min, alt_max [m MSL], weight)
_PROPS = {
    "C172": (45, 62, 300, 2400, 5),
    "PA28": (45, 62, 300, 2400, 4),
    "C182": (52, 72, 300, 2700, 2),
    "DA40": (52, 70, 300, 2700, 2),
    "SR22": (68, 92, 450, 3000, 3),
    "BE36": (68, 88, 450, 3000, 1),
    "PC12": (100, 130, 900, 3000, 1),
    "BE20": (105, 130, 900, 3000, 1),
    "AT76": (110, 130, 1200, 3000, 1),
    "DH8D": (115, 130, 1200, 3000, 1),
}
_JETS = {
    "B738": (120, 250, 1500, 11000, 4),
    "A320": (120, 250, 1500, 11000, 4),
    "A20N": (120, 250, 1500, 11000, 2),
    "E190": (120, 240, 1500, 11000, 2),
    "CRJ9": (120, 240, 1500, 11000, 1),
    "C56X": (120, 220, 1500, 11000, 1),
    "B77W": (130, 250, 1500, 11000, 1),
}


@dataclass
class Truth:
    """Dense true trajectory of one aircraft, uniformly sampled every `dt` seconds from `t0` (unix)."""

    icao: str
    t0: float
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    f0: float = 0.0  # blade-pass fundamental, Hz (0 for jets)
    harm_amps: np.ndarray = field(default_factory=lambda: np.empty(0))  # relative amplitude of harmonic 1..K
    level_db: float = 0.0  # source level relative to the nominal prop
    category: str = "prop"
    type_code: str | None = None
    dt: float = TRUTH_DT

    @property
    def t(self) -> np.ndarray:
        """Unix time of every dense sample."""
        return self.t0 + self.dt * np.arange(len(self.lat))


@dataclass
class SimWorld:
    """Simulated traffic: ADS-B-like `tracks`, the dense `truths` they were sampled from (same order),
    reported track angle per ADS-B sample, and metadata."""

    tracks: list[Track]
    truths: list[Truth]
    track_deg: list[np.ndarray] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- traffic


def _ou(rng: np.random.Generator, n: int, sigma: float, tau_s: float) -> np.ndarray:
    """Stationary Ornstein-Uhlenbeck sequence sampled every TRUTH_DT."""
    a = np.exp(-TRUTH_DT / tau_s)
    e = rng.standard_normal(n) * sigma * np.sqrt(1 - a * a)
    e[0] = rng.standard_normal() * sigma
    return lfilter([1.0], [1.0, -a], e)


def _pulses(rng: np.random.Generator, n: int, every_s: float, make) -> np.ndarray:
    """Sum of rectangular pulses at Poisson times; `make()` returns (value, duration_s)."""
    x = np.zeros(n)
    t = rng.exponential(every_s)
    while t < n * TRUTH_DT:
        val, dur = make()
        i = int(t / TRUTH_DT)
        x[i : i + int(dur / TRUTH_DT)] += val
        t += dur + rng.exponential(every_s)
    return x


def _fly(rng, lat0, lon0, hdg0, n, spec, jet: bool, turn_every_s: float = 300.0):
    """Integrate one smooth flight of n dense samples. Returns lat, lon, alt, gs, hdg arrays."""
    v_lo, v_hi, a_lo, a_hi, _ = spec
    rate = 1.5 if jet else 3.0  # deg/s; standard-rate turn for props
    w = _ou(rng, n, 0.04, 60.0)  # slow heading drift, deg/s
    w += _pulses(rng, n, turn_every_s, lambda: (rate * rng.choice([-1.0, 1.0]), rng.uniform(15, 120) / rate))
    w = uniform_filter1d(w, 30, mode="nearest")  # 3 s roll-in / roll-out
    hdg = hdg0 + np.cumsum(w) * TRUTH_DT

    v0 = rng.uniform(v_lo, v_hi)
    v = np.clip(v0 + _ou(rng, n, 0.03 * v0, 120.0), v_lo, v_hi)
    v = uniform_filter1d(v, 50, mode="nearest")

    vs_max = 10.0 if jet else 4.0
    vs = _pulses(rng, n, 400.0, lambda: (rng.uniform(1, vs_max) * rng.choice([-1.0, 1.0]), rng.uniform(30, 150)))
    dev = np.cumsum(uniform_filter1d(vs, 50, mode="nearest")) * TRUTH_DT
    alt0 = rng.uniform(a_lo, a_hi)
    scale = min(1.0, (a_hi - alt0) / max(dev.max(), 1e-9), (alt0 - a_lo) / max(-dev.min(), 1e-9))
    alt = alt0 + dev * scale

    # WGS84 radii of curvature, so the ECEF speed of the path equals v
    h = np.radians(hdg)
    s0 = np.sin(np.radians(lat0))
    m0 = _WGS_A * (1 - _WGS_E2) / (1 - _WGS_E2 * s0 * s0) ** 1.5
    dlat = v * np.cos(h) * TRUTH_DT / (m0 + alt)
    lat = np.radians(lat0) + np.concatenate(([0.0], np.cumsum(dlat[:-1])))
    nn = _WGS_A / np.sqrt(1 - _WGS_E2 * np.sin(lat) ** 2)
    dlon = v * np.sin(h) * TRUTH_DT / ((nn + alt) * np.cos(lat))
    lon = np.radians(lon0) + np.concatenate(([0.0], np.cumsum(dlon[:-1])))
    return np.degrees(lat), np.degrees(lon), alt, v, hdg


def _sample_adsb(rng, icao, t0, lat, lon, alt, gs, hdg, spec_name, category, dt_range):
    """ADS-B-like irregular, quantised samples of a dense trajectory. Returns (Track, track_deg)."""
    n = len(lat)
    span = (n - 1) * TRUTH_DT
    k = int(span / dt_range[0]) + 2
    ts = rng.uniform(0, dt_range[1]) + np.cumsum(rng.uniform(dt_range[0], dt_range[1], k))
    ts = np.round(ts[ts < span], 3)
    x = ts / TRUTH_DT
    grid = np.arange(n)
    trk = Track(
        icao=icao,
        t=t0 + ts,
        lat=np.round(np.interp(x, grid, lat), 5),
        lon=np.round(np.interp(x, grid, lon), 5),
        alt=np.round(np.interp(x, grid, alt) / (25 * FT)) * 25 * FT,
        gs=np.round(np.interp(x, grid, gs) / (0.1 * KT)) * 0.1 * KT,
        type_code=spec_name,
        category=category,
    )
    return trk, np.round(np.interp(x, grid, hdg) % 360.0, 1) % 360.0


def make_world(
    n: int,
    bbox: tuple[float, float, float, float],
    t0: float,
    duration_s: float,
    seed: int,
    *,
    prop_fraction: float = 0.8,
    dt_range: tuple[float, float] = (2.0, 6.0),
    airport: tuple[float, float] | None = None,
    n_airport: int = 0,
) -> SimWorld:
    """Random traffic in bbox=(lat_min, lon_min, lat_max, lon_max) during [t0, t0+duration_s].

    The last `n_airport` of the n flights are props departing from, arriving at, or loitering
    around `airport` (lat, lon). Returns tracks together with their dense truth.
    """
    rng = np.random.default_rng(seed)
    la0, lo0, la1, lo1 = bbox
    tracks, truths, track_deg, used = [], [], [], set()
    for i in range(n):
        at_airport = airport is not None and i >= n - n_airport
        jet = (not at_airport) and rng.random() >= prop_fraction
        table = _JETS if jet else _PROPS
        names = list(table)
        wts = np.array([table[k][4] for k in names], dtype=float)
        while True:
            name = names[rng.choice(len(names), p=wts / wts.sum())]
            spec = table[name]
            length = rng.uniform(360, 1800)
            start = rng.uniform(t0 - 0.3 * length, t0 + duration_s - 0.3 * length)
            ta, tb = max(start, t0), min(start + length, t0 + duration_s)
            nn = int((tb - ta) / TRUTH_DT)
            if nn < 600:
                continue
            kind = rng.choice(["dep", "arr", "local"]) if at_airport else "cruise"
            if at_airport:
                m_lat, m_lon = metres_per_degree(airport[0])
                rad = rng.uniform(0, 6000.0 if kind == "local" else 800.0)
                ang = rng.uniform(0, 2 * np.pi)
                lat_s = airport[0] + rad * np.cos(ang) / m_lat
                lon_s = airport[1] + rad * np.sin(ang) / m_lon
                hdg0 = rng.uniform(0, 360)
            else:
                lat_s, lon_s = rng.uniform(la0, la1), rng.uniform(lo0, lo1)
                m_lat, m_lon = metres_per_degree(lat_s)  # head roughly towards another point in the box
                dn = (rng.uniform(la0, la1) - lat_s) * m_lat
                de = (rng.uniform(lo0, lo1) - lon_s) * m_lon
                hdg0 = np.degrees(np.arctan2(de, dn)) + rng.normal(0, 15)
            if kind == "local":
                spec = (min(spec[0], 50.0), min(spec[1], 65.0), 300.0, 800.0, 0)
            lat, lon, alt, gs, hdg = _fly(rng, lat_s, lon_s, hdg0, nn, spec, jet, 45.0 if kind == "local" else 300.0)
            if kind in ("dep", "arr"):  # smooth climb-out from pattern altitude
                low = rng.uniform(300, 450)
                x = np.clip(np.arange(nn) * TRUTH_DT / max((alt[0] - low) / 3.0, 30.0), 0, 1)
                alt = low + (alt - low) * x * x * (3 - 2 * x)
            if kind == "arr":  # an arrival is a time-reversed departure
                lat, lon, alt, gs, hdg = lat[::-1], lon[::-1], alt[::-1], gs[::-1], hdg[::-1] + 180.0
            inside = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
            if not inside.all():  # keep the longest part inside the box, as a bbox-limited feed would
                edges = np.flatnonzero(np.diff(np.concatenate(([0], inside.view(np.int8), [0]))))
                runs = edges.reshape(-1, 2)
                a, b = runs[np.argmax(runs[:, 1] - runs[:, 0])]
                lat, lon, alt, gs, hdg = lat[a:b], lon[a:b], alt[a:b], gs[a:b], hdg[a:b]
                ta += a * TRUTH_DT
            if len(lat) >= 600:
                break
        while True:
            icao = f"{int(rng.integers(0x100000, 0xFFFFFF)):06x}"
            if icao not in used:
                used.add(icao)
                break
        category = "jet" if jet else "prop"
        if jet:
            f0, amps, level = 0.0, np.empty(0), 0.0
        else:
            f0 = float(rng.uniform(70, 140))
            k = np.arange(1, int(rng.integers(3, 6)) + 1)
            amps = k ** -rng.uniform(0.7, 1.5) * rng.uniform(0.7, 1.3, len(k))
            amps[0] = 1.0
            level = float(np.clip(rng.normal(0, 2), -4, 4))
        lat, lon, alt = np.ascontiguousarray(lat), np.ascontiguousarray(lon), np.ascontiguousarray(alt)
        truths.append(Truth(icao, float(ta), lat, lon, alt, f0, amps, level, category, name))
        trk, td = _sample_adsb(rng, icao, float(ta), lat, lon, alt, gs, hdg, name, category, dt_range)
        tracks.append(trk)
        track_deg.append(td)
    meta = {"bbox": list(bbox), "t0": float(t0), "duration_s": float(duration_s), "seed": int(seed)}
    if airport is not None:
        meta["airport"] = {"lat": float(airport[0]), "lon": float(airport[1])}
    return SimWorld(tracks, truths, track_deg, meta)



def world_from_tracks(tracks: list[Track], seed: int = 0) -> SimWorld:
    """Wrap REAL ADS-B tracks as a SimWorld so audio can be synthesised for real traffic.

    The dense path is a shape-preserving (PCHIP) interpolation of the reported points; every
    non-jet gets a random blade-pass tone, like the simulated props.
    """
    from scipy.interpolate import PchipInterpolator

    rng = np.random.default_rng(seed)
    truths = []
    for tr in tracks:
        td = np.arange(tr.t[0], tr.t[-1], TRUTH_DT)
        lat, lon, alt = PchipInterpolator(tr.t, np.column_stack([tr.lat, tr.lon, tr.alt]))(td).T
        if tr.category == "jet":
            f0, amps, level = 0.0, np.empty(0), 0.0
        else:
            f0 = float(rng.uniform(70, 140))
            k = np.arange(1, int(rng.integers(3, 6)) + 1)
            amps = k ** -rng.uniform(0.7, 1.5) * rng.uniform(0.7, 1.3, len(k))
            amps[0] = 1.0
            level = float(np.clip(rng.normal(0, 2), -4, 4))
        cat = "jet" if tr.category == "jet" else "prop"
        truths.append(Truth(tr.icao, float(tr.t[0]), lat, lon, alt, f0, amps, level, cat, tr.type_code))
    return SimWorld(list(tracks), truths, [], {"seed": int(seed), "real_tracks": True})


def make_tracks(
    n: int,
    bbox: tuple[float, float, float, float],
    t0: float,
    duration_s: float,
    seed: int,
    *,
    prop_fraction: float = 0.8,
    dt_range: tuple[float, float] = (2.0, 6.0),
) -> list[Track]:
    """ADS-B-like tracks only; use `make_world` to also get the dense truth needed for audio."""
    return make_world(n, bbox, t0, duration_s, seed, prop_fraction=prop_fraction, dt_range=dt_range).tracks


# ----------------------------------------------------------------------------- geometry


def _ranges(world: SimWorld, obs, t_lo: float, t_hi: float, category: str = "prop"):
    """Yield (index, truth, i0, slant_range[i0:i1]) for aircraft with dense samples in [t_lo, t_hi]."""
    o = lla_to_ecef(*obs)
    for idx, tr in enumerate(world.truths):
        if tr.category != category:
            continue
        i0 = max(int(np.ceil((t_lo - tr.t0) / tr.dt)), 0)
        i1 = min(int(np.floor((t_hi - tr.t0) / tr.dt)) + 1, len(tr.lat))
        if i1 - i0 < 4:
            continue
        p = lla_to_ecef(tr.lat[i0:i1], tr.lon[i0:i1], tr.alt[i0:i1])
        yield idx, tr, i0, np.linalg.norm(p - o, axis=1)


def heard_events(
    world: SimWorld,
    obs_lat: float,
    obs_lon: float,
    obs_h: float,
    t_rec_start: float,
    duration_s: float,
    c: float = SPEED_OF_SOUND,
    max_range_m: float = SILENCE_RADIUS_M,
) -> list[dict]:
    """Ground truth for every prop flyover (local minimum of slant range below max_range_m) whose
    delayed CPA falls inside the recording. Sorted by delayed CPA."""
    out = []
    obs = (obs_lat, obs_lon, obs_h)
    for idx, tr, i0, r in _ranges(world, obs, t_rec_start - max_range_m / c - 5, t_rec_start + duration_s):
        if r.min() > max_range_m:
            continue
        peaks, _ = find_peaks(-r, prominence=50.0)
        for j in peaks:
            if r[j] > max_range_m:
                continue
            den = r[j - 1] - 2 * r[j] + r[j + 1]
            d = 0.5 * (r[j - 1] - r[j + 1]) / den  # parabolic sub-sample refinement
            r_cpa = r[j] - 0.25 * (r[j - 1] - r[j + 1]) * d
            t_cpa = tr.t0 + (i0 + j + d) * tr.dt
            t_del = t_cpa + r_cpa / c
            if not 0.0 <= t_del - t_rec_start <= duration_s:
                continue
            k = i0 + j
            p = lla_to_ecef(tr.lat[k - 1 : k + 2], tr.lon[k - 1 : k + 2], tr.alt[k - 1 : k + 2])
            out.append(
                {
                    "icao": tr.icao,
                    "track_index": idx,
                    "type_code": tr.type_code,
                    "f0": float(tr.f0),
                    "t_cpa": float(t_cpa),
                    "range_cpa": float(r_cpa),
                    "t_cpa_delayed": float(t_del),
                    "t_cpa_audio": float(t_cpa - t_rec_start),
                    "t_cpa_delayed_audio": float(t_del - t_rec_start),
                    "v_cpa": float(np.linalg.norm(p[2] - p[0]) / (2 * tr.dt)),
                    "alt_cpa": float(tr.alt[k]),
                }
            )
    return sorted(out, key=lambda e: e["t_cpa_delayed"])


def _inrange_intervals(world, obs, t_rec_start, duration_s, c, radius) -> dict[int, list[tuple[float, float]]]:
    """Per prop index: audio-time intervals (clipped to the recording) during which sound emitted
    within `radius` of the observer is arriving."""
    out: dict[int, list[tuple[float, float]]] = {}
    for idx, tr, i0, r in _ranges(world, obs, t_rec_start - radius / c - 5, t_rec_start + duration_s):
        ta = tr.t0 - t_rec_start + (i0 + np.arange(len(r))) * tr.dt + r / c
        m = (r < radius) & (ta >= 0) & (ta <= duration_s)
        if m.any():
            e = np.flatnonzero(np.diff(np.concatenate(([0], m.view(np.int8), [0])))).reshape(-1, 2)
            out[idx] = [(float(ta[a]), float(ta[b - 1])) for a, b in e]
    return out


def _quiet_intervals(inrange: dict, duration_s: float, pad_s: float = 5.0) -> list[list[float]]:
    """Complement of the union of in-range intervals within [0, duration_s]."""
    busy = sorted((a - pad_s, b + pad_s) for iv in inrange.values() for a, b in iv)
    quiet, cur = [], 0.0
    for a, b in busy:
        if a > cur:
            quiet.append([round(cur, 2), round(a, 2)])
        cur = max(cur, b)
    if cur < duration_s:
        quiet.append([round(cur, 2), float(duration_s)])
    return quiet


# ----------------------------------------------------------------------------- audio


def _noise_psd(f: np.ndarray) -> np.ndarray:
    """One-sided background PSD shape, pink + brown, rolled off below 8 Hz; equals 1 at 100 Hz."""
    g = np.maximum(f, 1e-3)
    s = (100.0 / g) * (1 + 30.0 / g) / 1.3
    return s * (g / 8.0) ** 4 / (1 + (g / 8.0) ** 4)


def _coloured_noise(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    """Gaussian noise with one-sided PSD `_noise_psd` (units^2/Hz)."""
    m = sfft.next_fast_len(n, real=True)
    spec = sfft.rfft(rng.standard_normal(m), workers=-1)
    spec *= np.sqrt(_noise_psd(sfft.rfftfreq(m, 1 / sr)) * sr / 2)
    spec[0] = 0
    return sfft.irfft(spec, m, workers=-1)[:n]


def _noise_rms(sr: int) -> float:
    """Analytic RMS of the background noise for this sample rate."""
    f = np.linspace(0, sr / 2, 20001)
    return float(np.sqrt(np.trapezoid(_noise_psd(f), f)))


def _absorption_db_per_km(f):
    """Rough atmospheric absorption (ISO 9613-1, 20 degC / 70 % RH fit), dB/km."""
    return 0.34 * (np.asarray(f) / 125.0) ** 1.5


def synth_recording(
    world: SimWorld,
    obs_lat: float,
    obs_lon: float,
    obs_h: float,
    t_rec_start: float,
    duration_s: float,
    sr: int = 2000,
    seed: int = 0,
    *,
    snr_db: float = DEFAULT_SNR_DB,
    c: float = SPEED_OF_SOUND,
    background: bool = True,
    transients: bool = True,
    hum_hz: float = 60.0,
    max_range_m: float = AUDIBLE_RANGE_M,
) -> np.ndarray:
    """Audio (float32, roughly +-1 full scale) heard at the observer from t_rec_start (unix).

    snr_db: fundamental of a nominal prop at 1 km vs background power in 1 Hz at 100 Hz.
    background=False returns the aircraft tones alone, at the same scale.
    """
    n = int(round(duration_s * sr))
    obs = (obs_lat, obs_lon, obs_h)
    t_lo, t_hi = t_rec_start - max_range_m / c - 5, t_rec_start + duration_s
    a_ref = np.sqrt(2.0) * 10 ** (snr_db / 20.0) * 1000.0  # tone amplitude x range
    x = np.zeros(n)

    for idx, tr, i0, r in _ranges(world, obs, t_lo, t_hi):
        near = np.flatnonzero(r < max_range_m)
        if len(near) == 0:
            continue
        a, b = max(near[0] - 2, 0), min(near[-1] + 3, len(r))
        if b - a < 4:
            continue
        r = r[a:b]
        te = (tr.t0 - t_rec_start) + (i0 + a + np.arange(b - a)) * tr.dt  # audio-relative emission time
        ta = te + r / c  # strictly increasing while |v_r| < c
        n0, n1 = max(int(np.ceil(ta[0] * sr)), 0), min(int(np.floor(ta[-1] * sr)), n - 1)
        if n1 - n0 < 2:
            continue
        te_g, r_g = CubicSpline(ta, np.column_stack([te, r]))(np.arange(n0, n1 + 1) / sr).T
        arng = np.random.default_rng([seed, idx])
        am = 1 + 0.1 * np.clip(_ou(arng, b - a, 1.0, 3.0), -3, 3)  # slow amplitude modulation at the source
        gain = a_ref * 10 ** (tr.level_db / 20.0) / r_g * np.interp(te_g, te, am)
        gain *= np.clip((max_range_m - r_g) / (0.1 * max_range_m), 0, 1)  # fade in/out at the range limit
        y = np.zeros(n1 - n0 + 1)
        for k, amp in enumerate(tr.harm_amps, start=1):
            fk = k * tr.f0
            if fk * c / (c - 135.0) > 0.47 * sr:
                break
            att = 10 ** (-_absorption_db_per_km(fk) * r_g / 1000.0 / 20.0)
            y += amp * att * np.sin(2 * np.pi * fk * te_g + arng.uniform(0, 2 * np.pi))
        x[n0 : n1 + 1] += gain * y

    scale = 0.05 / _noise_rms(sr)
    if not background:
        return (x * scale).astype(np.float32)

    rng = np.random.default_rng([seed, 1 << 40])
    t = np.arange(n) / sr
    x += _coloured_noise(rng, n, sr)

    # jets: broadband rumble only, power ~ 1/r^2 at the retarded time
    p_jet = np.zeros(n)
    for idx, tr, i0, r in _ranges(world, obs, t_lo, t_hi, "jet"):
        if r.min() > 2 * max_range_m:
            continue
        ta = (tr.t0 - t_rec_start) + (i0 + np.arange(len(r))) * tr.dt + r / c
        p_jet += np.interp(t, ta, 10 ** 1.5 * (1000.0 / r) ** 2, left=0.0, right=0.0)
    if p_jet.any():
        x += np.sqrt(p_jet) * _coloured_noise(rng, n, sr)

    # mains hum with a slowly wandering frequency
    drift = np.cumsum(uniform_filter1d(rng.standard_normal(n), 20 * sr, mode="nearest")) / sr * 2.0
    for k, db in enumerate((25.0, 12.0, 18.0, 6.0, 10.0), start=1):
        if k * hum_hz < 0.45 * sr:
            x += np.sqrt(2.0) * 10 ** (db / 20.0) * np.sin(2 * np.pi * k * (hum_hz * t + drift) + rng.uniform(0, 2 * np.pi))

    if transients:  # occasional broadband thumps / clicks
        rms = _noise_rms(sr)
        tt = rng.exponential(90.0)
        while tt < duration_s:
            m = min(int(1.5 * sr), n - int(tt * sr))
            burst = rng.standard_normal(m) * np.exp(-np.arange(m) / sr / rng.uniform(0.05, 0.3))
            x[int(tt * sr) : int(tt * sr) + m] += rng.uniform(2, 6) * rms * burst
            tt += rng.exponential(90.0)

    return np.clip(x * scale, -1.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------- scenarios


def _pick_window(world: SimWorld, rng, n_events: int, duration_s: float, c: float):
    """Search for (observer, t_rec_start, events) with exactly n_events prop flyovers and silence otherwise."""
    la0, lo0, la1, lo1 = world.meta["bbox"]
    w0, w1 = world.meta["t0"], world.meta["t0"] + world.meta["duration_s"]
    step = 50  # 5 s coarse samples
    props = [(i, tr) for i, tr in enumerate(world.truths) if tr.category == "prop"]
    lat = np.concatenate([tr.lat[::step] for _, tr in props])
    lon = np.concatenate([tr.lon[::step] for _, tr in props])
    alt = np.concatenate([tr.alt[::step] for _, tr in props])
    tt = np.concatenate([tr.t[::step] for _, tr in props])
    ids = np.concatenate([np.full(len(tr.lat[::step]), i) for i, tr in props])
    d_lo, d_hi = 500.0, (3000.0 if n_events == 2 else 2000.0)
    mla, mlo = 0.15 * (la1 - la0), 0.15 * (lo1 - lo0)

    for _ in range(6000):
        olat, olon = rng.uniform(la0 + mla, la1 - mla), rng.uniform(lo0 + mlo, lo1 - mlo)
        elev = float(np.round(rng.uniform(5, 80), 1))
        m_lat, m_lon = metres_per_degree(olat)
        r = np.sqrt(((lat - olat) * m_lat) ** 2 + ((lon - olon) * m_lon) ** 2 + (alt - elev) ** 2)
        near = np.flatnonzero(r < SILENCE_RADIUS_M + 400)
        if len(near) == 0:
            continue
        passes = []  # (id, t_first, t_last, r_min, t_at_r_min)
        for i in np.unique(ids[near]):
            k = near[ids[near] == i]
            passes.append((int(i), tt[k[0]], tt[k[-1]], r[k].min(), tt[k[np.argmin(r[k])]]))
        good = [p for p in passes if d_lo <= p[3] <= d_hi]
        if n_events == 2:
            picks = [
                (a, b)
                for a in good
                for b in good
                if b[1] - a[2] >= 180.0 and b[2] - a[1] <= duration_s - 240.0
            ]
        else:
            picks = [(a,) for a in good]
        for pick in picks:
            first, last = pick[0], pick[-1]
            if n_events == 2:
                lo = max(w0 + 30, last[2] + 120 - duration_s)
                hi = min(first[1] - 120, w1 - duration_s)
            else:
                lo = max(w0 + 30, first[4] - 55.0)
                hi = min(first[4] - 35.0, w1 - duration_s)
            if hi <= lo:
                continue
            start = float(np.round(rng.uniform(lo, hi), 2))
            chosen = {p[0] for p in pick}
            if any(p[0] not in chosen and p[1] <= start + duration_s + 60 and p[2] >= start - 60 for p in passes):
                continue
            # verify against the dense truth
            ev = heard_events(world, olat, olon, elev, start, duration_s, c, SILENCE_RADIUS_M)
            inr = _inrange_intervals(world, (olat, olon, elev), start, duration_s, c, SILENCE_RADIUS_M)
            if len(ev) != n_events or {e["track_index"] for e in ev} != chosen or set(inr) != chosen:
                continue
            if not all(d_lo <= e["range_cpa"] <= d_hi for e in ev):
                continue
            return (float(olat), float(olon), elev), start, ev, inr
    raise RuntimeError("no solvable scenario found; try another seed or more tracks")


def make_scenario(
    seed: int,
    *,
    n_tracks: int = 240,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    two_events: bool = True,
    sr: int = 2000,
    snr_db: float = DEFAULT_SNR_DB,
    c: float = SPEED_OF_SOUND,
) -> dict:
    """A ready-made solvable scenario, deterministic per seed.

    two_events=True: a 30-40 min recording in which exactly two props pass within 0.5-3 km of the
    observer, several minutes apart, and no other prop comes within SILENCE_RADIUS_M.
    two_events=False: a 90 s clip with a single flyover within 0.5-2 km.
    """
    rng = np.random.default_rng([seed, 7])
    la0, lo0, la1, lo1 = bbox
    t0 = 1_750_000_000.0 + float(rng.integers(0, 200 * 86400))
    airport = (float(rng.uniform(la0 + 0.3 * (la1 - la0), la1 - 0.3 * (la1 - la0))),
               float(rng.uniform(lo0 + 0.3 * (lo1 - lo0), lo1 - 0.3 * (lo1 - lo0))))
    world = make_world(n_tracks, bbox, t0, 6000.0, seed, airport=airport, n_airport=n_tracks // 4)
    duration = float(rng.integers(1800, 2401)) if two_events else 90.0
    obs, start, events, inr = _pick_window(world, rng, 2 if two_events else 1, duration, c)
    audio = synth_recording(world, *obs, start, duration, sr, seed, snr_db=snr_db, c=c)
    return {
        "seed": int(seed),
        "two_events": bool(two_events),
        "world": world,
        "observer": {"lat": obs[0], "lon": obs[1], "elev": obs[2]},
        "t_rec_start": start,
        "duration": duration,
        "audio": audio,
        "sr": int(sr),
        "c": float(c),
        "snr_db": float(snr_db),
        "events": events,
        "quiet_intervals": _quiet_intervals(inr, duration),
        "silence_radius_m": SILENCE_RADIUS_M,
        "bbox": list(bbox),
        "airport": world.meta["airport"],
    }


# ----------------------------------------------------------------------------- I/O


def write_wav(path: str | Path, x: np.ndarray, sr: int, *, pcm16: bool = True) -> None:
    """Write mono audio as 16-bit PCM (default) or 32-bit float WAV."""
    x = np.asarray(x)
    if pcm16:
        x = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        x = x.astype(np.float32)
    wavfile.write(str(path), int(sr), x)


def tracks_to_frame(world: SimWorld) -> pd.DataFrame:
    """One row per ADS-B point: icao, t, lat, lon, alt, gs, track, type_code, category."""
    frames = [
        pd.DataFrame(
            {"icao": tr.icao, "t": tr.t, "lat": tr.lat, "lon": tr.lon, "alt": tr.alt, "gs": tr.gs,
             "track": td, "type_code": tr.type_code, "category": tr.category}
        )
        for tr, td in zip(world.tracks, world.track_deg)
    ]
    return pd.concat(frames, ignore_index=True)


def save_scenario(out_dir: str | Path, scenario: dict) -> None:
    """Write tracks.parquet, audio.wav, truth.json and event_truth.npz (dense paths of the heard aircraft)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    world: SimWorld = scenario["world"]
    tracks_to_frame(world).to_parquet(d / "tracks.parquet", index=False)
    write_wav(d / "audio.wav", scenario["audio"], scenario["sr"])
    truth = {k: v for k, v in scenario.items() if k not in ("world", "audio")}
    truth["world_meta"] = world.meta
    (d / "truth.json").write_text(json.dumps(truth, indent=2))
    dense = {}
    for i in sorted({e["track_index"] for e in scenario["events"]}):
        if i < len(world.truths) and world.truths[i].icao == world.tracks[i].icao:
            tr = world.truths[i]
            dense[tr.icao] = np.column_stack([tr.t, tr.lat, tr.lon, tr.alt])
            dense[tr.icao + "_src"] = np.concatenate(([tr.f0, tr.level_db], tr.harm_amps))
    np.savez_compressed(d / "event_truth.npz", **dense)


def load_scenario(in_dir: str | Path) -> dict:
    """Inverse of `save_scenario`. The returned world holds all tracks, but dense truth only for the
    heard aircraft (placed at their track index; other entries are absent, so `truths` is a short list)."""
    d = Path(in_dir)
    truth = json.loads((d / "truth.json").read_text())
    df = pd.read_parquet(d / "tracks.parquet")
    tracks, track_deg = [], []
    for icao, g in df.groupby("icao", sort=False):
        tracks.append(
            Track(icao, g["t"].to_numpy(), g["lat"].to_numpy(), g["lon"].to_numpy(), g["alt"].to_numpy(),
                  g["gs"].to_numpy(), g["type_code"].iloc[0], g["category"].iloc[0])
        )
        track_deg.append(g["track"].to_numpy())
    by_icao = {t.icao: t for t in tracks}
    truths = []
    with np.load(d / "event_truth.npz") as z:
        for key in z.files:
            if key.endswith("_src"):
                continue
            a, src = z[key], z[key + "_src"]
            truths.append(Truth(key, float(a[0, 0]), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].copy(), float(src[0]),
                                src[2:].copy(), float(src[1]), "prop", by_icao[key].type_code))
    sr, audio = wavfile.read(str(d / "audio.wav"))
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32767.0
    out = {k: v for k, v in truth.items() if k != "world_meta"}
    out["world"] = SimWorld(tracks, truths, track_deg, truth["world_meta"])
    out["audio"] = audio.astype(np.float32)
    out["sr"] = int(sr)
    return out


# ----------------------------------------------------------------------------- quick look


def plot_spectrogram(scenario: dict, path: str | Path, fmax: float = 620.0) -> None:
    """Quick-look PNG: whole recording plus a zoom on each truth event (4 s window, dB over per-bin median)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram

    sr = scenario["sr"]
    f, t, s = spectrogram(scenario["audio"].astype(np.float64), sr, nperseg=4 * sr, noverlap=3 * sr, window="hann")
    keep = (f >= 20) & (f <= fmax)
    f, s = f[keep], 10 * np.log10(s[keep] + 1e-30)
    s -= np.median(s, axis=1, keepdims=True)
    ev = scenario["events"]
    fig, axes = plt.subplots(1 + len(ev), 1, figsize=(16, 4 + 9 * len(ev)), squeeze=False,
                             gridspec_kw={"height_ratios": [4] + [9] * len(ev)})
    ext = [t[0], t[-1], f[0], f[-1]]
    kw = dict(origin="lower", aspect="auto", extent=ext, vmin=0, vmax=14, cmap="magma", interpolation="nearest")
    axes[0, 0].imshow(s, **kw)
    axes[0, 0].set_title(f"seed {scenario['seed']}: full recording (dB above per-bin median)")
    for a, b in scenario["quiet_intervals"]:
        axes[0, 0].plot([a, b], [f[0] + 4, f[0] + 4], color="cyan", lw=3)
    for ax, e in zip(axes[1:, 0], ev):
        ax.imshow(s, **kw)
        tc = e["t_cpa_delayed_audio"]
        ax.set_xlim(max(tc - 100, t[0]), min(tc + 100, t[-1]))
        ax.set_ylim(0.6 * e["f0"], min(2.5 * e["f0"], f[-1]))
        ax.plot([tc], [e["f0"]], marker="+", color="cyan", ms=12)
        ax.set_title(f"{e['icao']} {e['type_code']}  f0={e['f0']:.1f} Hz  d={e['range_cpa']:.0f} m  "
                     f"v={e['v_cpa']:.0f} m/s  heard CPA at {tc:.1f} s")
    for ax in axes[:, 0]:
        ax.set_xlabel("audio time [s]")
        ax.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI: write a scenario directory."""
    ap = argparse.ArgumentParser(description="Generate a synthetic dopploc scenario.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--single", action="store_true", help="single-event 90 s clip instead of two events")
    ap.add_argument("--n-tracks", type=int, default=240)
    ap.add_argument("--snr-db", type=float, default=DEFAULT_SNR_DB)
    ap.add_argument("--plot", action="store_true", help="also write spectrogram.png")
    a = ap.parse_args(argv)
    sc = make_scenario(a.seed, n_tracks=a.n_tracks, two_events=not a.single, snr_db=a.snr_db)
    save_scenario(a.out, sc)
    if a.plot:
        plot_spectrogram(sc, Path(a.out) / "spectrogram.png")
    o = sc["observer"]
    print(f"wrote {a.out}: observer {o['lat']:.5f},{o['lon']:.5f} elev {o['elev']} m, "
          f"t_rec_start {sc['t_rec_start']}, {sc['duration']:.0f} s")
    for e in sc["events"]:
        print(f"  {e['icao']} {e['type_code']} f0={e['f0']:.1f} d={e['range_cpa']:.0f} m v={e['v_cpa']:.0f} m/s "
              f"heard at {e['t_cpa_delayed_audio']:.1f} s")


if __name__ == "__main__":
    main()
