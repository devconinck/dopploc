"""Flight geometry and exact (retarded-time) Doppler physics.

A raw ADS-B `Track` is turned into a `TrackModel`: ECEF position/velocity on a uniform time base
(default 1 s), reconstructed between nodes with a cubic Hermite (C1, so velocity is continuous).
All CPA and Doppler computations use that one representation.

Sign conventions follow `dopploc.types`: v_r = d(range)/dt at EMISSION, f = f0 * c / (c + v_r).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d

from .geo import lla_to_ecef
from .types import SPEED_OF_SOUND, Track

MODEL_DT = 1.0  # s, uniform node spacing of TrackModel
MAX_GAP_S = 60.0  # raw ADS-B gaps longer than this are not interpolated across
ALT_SMOOTH_S = 4.0  # Gaussian sigma applied to altitude (ADS-B altitude is quantised to 25 ft)


# --------------------------------------------------------------------------------------------
# Track model
# --------------------------------------------------------------------------------------------
@dataclass
class TrackModel:
    """Uniformly resampled track. Node k is at time t0 + k*dt.

    P, V       : (n, 3) ECEF position [m] and velocity [m/s] at the nodes.
    ok         : (n-1,) uint8, 1 where interval [k, k+1] is backed by data (no long raw gap).
    lat/lon/alt: (n,) geodetic node positions (deg, deg, m MSL).
    enu        : (n, 3) velocity in the local east/north/up frame of each node [m/s].
    speed      : (n,) 3-D speed |V| [m/s].
    """

    t0: float
    dt: float
    P: np.ndarray
    V: np.ndarray
    ok: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    enu: np.ndarray
    speed: np.ndarray

    @property
    def n(self) -> int:
        return len(self.P)

    @property
    def t(self) -> np.ndarray:
        """Node times (unix s)."""
        return self.t0 + self.dt * np.arange(self.n)

    def _locate(self, t):
        s = (np.asarray(t, dtype=np.float64) - self.t0) / self.dt
        k = np.clip(np.floor(s).astype(np.int64), 0, max(self.n - 2, 0))
        return k, s - k

    def position(self, t) -> np.ndarray:
        """ECEF position at times `t` (Hermite; NaN outside the track)."""
        k, u = self._locate(t)
        u = u[..., None]
        h00, h10 = (1 + 2 * u) * (1 - u) ** 2, u * (1 - u) ** 2
        h01, h11 = u * u * (3 - 2 * u), u * u * (u - 1)
        out = h00 * self.P[k] + h10 * self.dt * self.V[k] + h01 * self.P[k + 1] + h11 * self.dt * self.V[k + 1]
        out[(u[..., 0] < 0) | (u[..., 0] > 1)] = np.nan
        return out

    def velocity(self, t) -> np.ndarray:
        """ECEF velocity at times `t` (derivative of the Hermite; NaN outside the track)."""
        k, u = self._locate(t)
        u = u[..., None]
        d00, d10 = 6 * u * (u - 1), (1 - u) * (1 - 3 * u)
        d01, d11 = -6 * u * (u - 1), u * (3 * u - 2)
        out = (d00 * self.P[k] + d01 * self.P[k + 1]) / self.dt + d10 * self.V[k] + d11 * self.V[k + 1]
        out[(u[..., 0] < 0) | (u[..., 0] > 1)] = np.nan
        return out


def track_ecef(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Raw track samples as (t, xyz) with xyz ECEF metres, shape (n, 3)."""
    return np.asarray(track.t, dtype=np.float64), lla_to_ecef(track.lat, track.lon, track.alt)


def resample(
    track: Track,
    dt: float = MODEL_DT,
    max_gap_s: float = MAX_GAP_S,
    alt_smooth_s: float = ALT_SMOOTH_S,
    i0: int = 0,
    i1: int | None = None,
) -> TrackModel | None:
    """Build a `TrackModel` from raw samples [i0:i1]. Returns None if there is nothing to interpolate."""
    t = np.asarray(track.t, dtype=np.float64)[i0:i1]
    if len(t) < 2 or t[-1] - t[0] < dt:
        return None
    lat = np.asarray(track.lat, dtype=np.float64)[i0:i1]
    lon = np.asarray(track.lon, dtype=np.float64)[i0:i1]
    alt = np.asarray(track.alt, dtype=np.float64)[i0:i1]
    n = int(math.floor((t[-1] - t[0]) / dt)) + 1
    tu = t[0] + dt * np.arange(n)
    if alt_smooth_s > 0:
        alt = np.interp(t, tu, gaussian_filter1d(np.interp(tu, t, alt), alt_smooth_s / dt, mode="nearest"))
    xyz = lla_to_ecef(lat, lon, alt)
    spline = CubicHermiteSpline(t, xyz, np.gradient(xyz, t, axis=0))
    P = np.ascontiguousarray(spline(tu))
    V = np.ascontiguousarray(spline(tu, 1))
    # interval validity: no long raw gap under either end of the uniform interval
    big = np.diff(t) > max_gap_s
    ia = np.clip(np.searchsorted(t, tu[:-1], "right") - 1, 0, len(big) - 1)
    ib = np.clip(np.searchsorted(t, tu[1:], "left") - 1, 0, len(big) - 1)
    ok = (~(big[ia] | big[ib])).astype(np.uint8)
    lat_u, lon_u, alt_u = np.interp(tu, t, lat), np.interp(tu, t, lon), np.interp(tu, t, alt)
    la, lo = np.radians(lat_u), np.radians(lon_u)
    sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
    enu = np.stack(
        [
            -so * V[:, 0] + co * V[:, 1],
            -sl * co * V[:, 0] - sl * so * V[:, 1] + cl * V[:, 2],
            cl * co * V[:, 0] + cl * so * V[:, 1] + sl * V[:, 2],
        ],
        axis=1,
    )
    return TrackModel(float(t[0]), float(dt), P, V, ok, lat_u, lon_u, alt_u, enu, np.linalg.norm(V, axis=1))


_CACHE: dict[int, tuple[Track, TrackModel | None]] = {}
_CACHE_MAX = 512


def track_model(track: Track) -> TrackModel | None:
    """Cached `resample(track)` with default settings (small FIFO cache keyed by object identity)."""
    hit = _CACHE.get(id(track))
    if hit is not None and hit[0] is track:
        return hit[1]
    model = resample(track)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[id(track)] = (track, model)
    return model


# --------------------------------------------------------------------------------------------
# numba helpers (shared with search.py / score.py)
# --------------------------------------------------------------------------------------------
@njit(cache=True, inline="always")
def herm(P, V, k, u, dt):
    """Hermite position and velocity inside node interval k at fraction u."""
    um = 1.0 - u
    h00 = (1.0 + 2.0 * u) * um * um
    h10 = u * um * um * dt
    h01 = u * u * (3.0 - 2.0 * u)
    h11 = u * u * (u - 1.0) * dt
    d00 = 6.0 * u * (u - 1.0) / dt
    d10 = um * (1.0 - 3.0 * u)
    d11 = u * (3.0 * u - 2.0)
    px = h00 * P[k, 0] + h10 * V[k, 0] + h01 * P[k + 1, 0] + h11 * V[k + 1, 0]
    py = h00 * P[k, 1] + h10 * V[k, 1] + h01 * P[k + 1, 1] + h11 * V[k + 1, 1]
    pz = h00 * P[k, 2] + h10 * V[k, 2] + h01 * P[k + 1, 2] + h11 * V[k + 1, 2]
    vx = d00 * (P[k, 0] - P[k + 1, 0]) + d10 * V[k, 0] + d11 * V[k + 1, 0]
    vy = d00 * (P[k, 1] - P[k + 1, 1]) + d10 * V[k, 1] + d11 * V[k + 1, 1]
    vz = d00 * (P[k, 2] - P[k + 1, 2]) + d10 * V[k, 2] + d11 * V[k + 1, 2]
    return px, py, pz, vx, vy, vz


@njit(cache=True, inline="always")
def cpa_root(P, V, k, dt, ox, oy, oz, g0, g1):
    """Root of g(u) = (P(u) - o) . V(u) in interval k given end values g0 < 0 <= g1.

    Returns (u, slant, speed). Linear estimate plus two regula-falsi steps on the Hermite.
    """
    ua, ga, ub, gb = 0.0, g0, 1.0, g1
    u = 0.0
    px = py = pz = vx = vy = vz = 0.0
    for _ in range(3):
        u = ua - ga * (ub - ua) / (gb - ga) if gb > ga else 0.5 * (ua + ub)
        px, py, pz, vx, vy, vz = herm(P, V, k, u, dt)
        g = (px - ox) * vx + (py - oy) * vy + (pz - oz) * vz
        if g < 0.0:
            ua, ga = u, g
        else:
            ub, gb = u, g
    slant = math.sqrt((px - ox) ** 2 + (py - oy) ** 2 + (pz - oz) ** 2)
    return u, slant, math.sqrt(vx * vx + vy * vy + vz * vz)


@njit(cache=True, inline="always")
def _arrival(P, k, tk, ox, oy, oz, c):
    return tk + math.sqrt((P[k, 0] - ox) ** 2 + (P[k, 1] - oy) ** 2 + (P[k, 2] - oz) ** 2) / c


@njit(cache=True)
def heard_ratio(P, V, ok, a, b, ta, dt, ox, oy, oz, c, t):
    """f_heard / f0 at arrival time t for the node range [a, b) whose node `a` is at time `ta`.

    Solves t = t_e + r(t_e)/c for the emission time t_e (bisection over node arrival times, which
    are monotonic for a subsonic source, then Newton on the Hermite) and evaluates the radial
    velocity AT EMISSION. NaN if no emission inside the track maps to t.
    """
    if b - a < 2 or not (t >= _arrival(P, a, ta, ox, oy, oz, c)):
        return np.nan
    if t > _arrival(P, b - 1, ta + (b - 1 - a) * dt, ox, oy, oz, c):
        return np.nan
    lo, hi = a, b - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if _arrival(P, mid, ta + (mid - a) * dt, ox, oy, oz, c) <= t:
            lo = mid
        else:
            hi = mid
    if not ok[lo]:
        return np.nan
    tk = ta + (lo - a) * dt
    t_lo = _arrival(P, lo, tk, ox, oy, oz, c)
    t_hi = _arrival(P, lo + 1, tk + dt, ox, oy, oz, c)
    u = (t - t_lo) / (t_hi - t_lo) if t_hi > t_lo else 0.5
    vr = 0.0
    for it in range(4):
        px, py, pz, vx, vy, vz = herm(P, V, lo, u, dt)
        rx, ry, rz = px - ox, py - oy, pz - oz
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        vr = (rx * vx + ry * vy + rz * vz) / r if r > 0.0 else 0.0
        if it == 3:
            break
        u -= (tk + u * dt + r / c - t) / (dt * (1.0 + vr / c))
        u = min(max(u, 0.0), 1.0)
    return c / (c + vr)


@njit(cache=True, parallel=True)
def _doppler_kernel(P, V, ok, t0, dt, obs, c, th, out):
    n = len(P)
    nrow = th.shape[0]  # 1 (shared times) or one row per observer
    for i in prange(obs.shape[0]):
        for j in range(th.shape[1]):
            out[i, j] = heard_ratio(P, V, ok, 0, n, t0, dt, obs[i, 0], obs[i, 1], obs[i, 2], c, th[i % nrow, j])


@njit(cache=True, parallel=True)
def _cpa_kernel(P, V, ok, t0, dt, obs, c, t_near, window, out):
    """Per observer: the interior local range minimum that is globally closest, or (if t_near is
    finite) the one whose delayed time is nearest t_near within +/- window. out[i] = t, slant, speed."""
    n = len(P)
    for i in prange(obs.shape[0]):
        ox, oy, oz = obs[i, 0], obs[i, 1], obs[i, 2]
        tn = t_near[i]
        a, b = 0, n - 1
        if not math.isnan(tn):
            a = max(0, int((tn - window - t0) / dt) - 60)
            b = min(n - 1, int((tn + window - t0) / dt) + 2)
        best = np.inf
        bt, bs, bv = np.nan, np.nan, np.nan
        if a < b:
            g0 = (P[a, 0] - ox) * V[a, 0] + (P[a, 1] - oy) * V[a, 1] + (P[a, 2] - oz) * V[a, 2]
            for k in range(a, b):
                g1 = (P[k + 1, 0] - ox) * V[k + 1, 0] + (P[k + 1, 1] - oy) * V[k + 1, 1] + (P[k + 1, 2] - oz) * V[k + 1, 2]
                if g0 < 0.0 and g1 >= 0.0 and ok[k]:
                    u, slant, speed = cpa_root(P, V, k, dt, ox, oy, oz, g0, g1)
                    t = t0 + (k + u) * dt
                    if math.isnan(tn):
                        crit = slant
                    else:
                        crit = abs(t + slant / c - tn)
                        if crit > window:
                            crit = np.inf
                    if crit < best:
                        best, bt, bs, bv = crit, t, slant, speed
                g0 = g1
        out[i, 0], out[i, 1], out[i, 2] = bt, bs, bv


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
@dataclass
class CPAResult:
    """Arrays over observers. `valid` is False where the track has no interior range minimum
    (closest point at a track end, or inside a data gap); the other fields are NaN there."""

    t_cpa: np.ndarray  # unix s of the true geometric CPA
    slant: np.ndarray  # m
    delayed_t_cpa: np.ndarray  # t_cpa + slant / c
    speed: np.ndarray  # 3-D speed at CPA, m/s
    valid: np.ndarray


def _observers(obs_lat, obs_lon, obs_h) -> np.ndarray:
    return np.ascontiguousarray(np.atleast_2d(lla_to_ecef(obs_lat, obs_lon, obs_h)).reshape(-1, 3))


def cpa(
    track: Track | TrackModel,
    obs_lat,
    obs_lon,
    obs_h,
    c: float = SPEED_OF_SOUND,
    *,
    t_near=None,
    window: float = 120.0,
) -> CPAResult:
    """Closest point of approach of one track to many observers (arrays broadcast to 1-D).

    Default: the closest interior local minimum of the 3-D slant range. With `t_near` (unix s,
    scalar or per observer): the local minimum whose DELAYED time is nearest `t_near` (within
    +/- `window` s) - used to follow one particular pass of a track that passes more than once.
    """
    model = track if isinstance(track, TrackModel) else track_model(track)
    obs = _observers(obs_lat, obs_lon, obs_h)
    out = np.full((len(obs), 3), np.nan)
    if model is not None and model.n >= 2:
        tn = np.full(len(obs), np.nan) if t_near is None else np.broadcast_to(np.asarray(t_near, float), len(obs)).copy()
        _cpa_kernel(model.P, model.V, model.ok, model.t0, model.dt, obs, float(c), tn, float(window), out)
    return CPAResult(out[:, 0], out[:, 1], out[:, 0] + out[:, 1] / c, out[:, 2], np.isfinite(out[:, 0]))


def model_doppler_batch(
    track: Track | TrackModel, obs_lat, obs_lon, obs_h, t_heard, f0: float = 1.0, c: float = SPEED_OF_SOUND
) -> np.ndarray:
    """Heard frequency for N observers. `t_heard` (unix s) is (T,) shared or (N, T). Returns (N, T)."""
    model = track if isinstance(track, TrackModel) else track_model(track)
    obs = _observers(obs_lat, obs_lon, obs_h)
    th = np.ascontiguousarray(np.atleast_2d(np.asarray(t_heard, dtype=np.float64)))
    out = np.full((len(obs), th.shape[1]), np.nan)
    if model is not None and model.n >= 2:
        _doppler_kernel(model.P, model.V, model.ok, model.t0, model.dt, obs, float(c), th, out)
    return f0 * out


def model_doppler(
    track: Track | TrackModel, obs_lat: float, obs_lon: float, obs_h: float, t_heard, f0: float = 1.0,
    c: float = SPEED_OF_SOUND,
) -> np.ndarray:
    """Exact heard frequency at arrival times `t_heard` (unix s) for one observer.

    f(t) = f0 * c / (c + v_r(t_e)) with t = t_e + r(t_e)/c. NaN where no emission maps to t.
    """
    th = np.asarray(t_heard, dtype=np.float64)
    return model_doppler_batch(track, obs_lat, obs_lon, obs_h, th.reshape(1, -1), f0, c)[0].reshape(th.shape)


def ideal_doppler(t, t_cpa_heard: float, f0: float, v: float, d: float, c: float = SPEED_OF_SOUND) -> np.ndarray:
    """Closed-form heard frequency for a straight, constant-speed pass.

    `t_cpa_heard` is the DELAYED CPA time (when the curve crosses f0), `d` the CPA slant distance.
    """
    tau = np.asarray(t, dtype=np.float64) - t_cpa_heard + d / c  # time since true CPA, at reception
    # emission time s (relative to CPA) solves tau = s + sqrt(d^2 + v^2 s^2) / c
    m2 = (v / c) ** 2
    s = (tau - np.sqrt(tau * tau * m2 + (1.0 - m2) * (d / c) ** 2)) / (1.0 - m2)
    vr = v * v * s / np.sqrt(d * d + v * v * s * s)
    return f0 * c / (c + vr)
