"""Geometry helpers shared by all modules. All functions are numpy-vectorised."""
from __future__ import annotations

import numpy as np

_A = 6378137.0  # WGS84 semi-major axis
_E2 = 6.69437999014e-3  # first eccentricity squared
EARTH_R = 6371008.8  # mean radius


def lla_to_ecef(lat, lon, h):
    """Geodetic (deg, deg, m) -> ECEF xyz, stacked on the last axis. Broadcasts.

    Heights are treated as ellipsoidal. Aircraft altitude and DEM elevation are both MSL, so the
    geoid offset is common to both and cancels in slant ranges.
    """
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    h = np.asarray(h, dtype=np.float64)
    sl, cl = np.sin(lat), np.cos(lat)
    n = _A / np.sqrt(1.0 - _E2 * sl * sl)
    return np.stack(
        np.broadcast_arrays((n + h) * cl * np.cos(lon), (n + h) * cl * np.sin(lon), (n * (1 - _E2) + h) * sl),
        axis=-1,
    )


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Broadcasts."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def offset_latlon(lat, lon, east_m, north_m):
    """Move (lat, lon) by small east/north offsets in metres (flat-earth, fine below ~50 km)."""
    dlat = np.degrees(np.asarray(north_m) / EARTH_R)
    dlon = np.degrees(np.asarray(east_m) / (EARTH_R * np.cos(np.radians(lat))))
    return lat + dlat, lon + dlon


def metres_per_degree(lat):
    """(metres per degree latitude, metres per degree longitude) at a latitude."""
    return np.radians(1.0) * EARTH_R, np.radians(1.0) * EARTH_R * np.cos(np.radians(lat))


# Named search regions: (lat_min, lon_min, lat_max, lon_max).
REGIONS = {
    "europe": (35.0, -11.0, 72.0, 32.0),
    "benelux": (49.4, 2.5, 53.7, 7.3),
    "conus": (24.0, -125.0, 50.0, -66.0),
}


def parse_time(s) -> float:
    """Unix seconds from a number or an ISO-8601 string (naive strings are taken as UTC)."""
    from datetime import datetime, timezone

    try:
        return float(s)
    except ValueError:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
