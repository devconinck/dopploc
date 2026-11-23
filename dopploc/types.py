"""Shared data contracts for dopploc. Every module exchanges these types only.

Conventions (binding for all modules)
- Time: float seconds. Absolute times are Unix epoch seconds (UTC). Audio times are
  seconds from the start of the recording.
- Angles: degrees, WGS84. Heights/altitudes: metres above mean sea level.
- Speeds: m/s. Frequencies: Hz. Distances: metres.
- Doppler sign: v_r = d(range)/dt at the moment of EMISSION, positive when receding.
  f_heard = f0 * c / (c + v_r).
- "CPA" = closest point of approach (true geometric minimum of slant range).
  "Delayed CPA" = the time the sound emitted at CPA reaches the observer
  = t_cpa + slant_range_cpa / c.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPEED_OF_SOUND = 343.0  # m/s, default (20 degC). Functions take `c` as a parameter.


@dataclass
class Track:
    """One aircraft's ADS-B trace. Arrays are 1-D, equal length, sorted by `t` (strictly increasing)."""

    icao: str  # hex id, lowercase
    t: np.ndarray  # unix seconds, float64
    lat: np.ndarray  # deg
    lon: np.ndarray  # deg
    alt: np.ndarray  # m MSL (NaN-free; on-ground points are dropped upstream)
    gs: np.ndarray  # reported ground speed m/s (may contain NaN; derive from positions if needed)
    type_code: str | None = None  # ICAO type designator, e.g. "C172", "B738"
    category: str = "unknown"  # one of: "prop", "jet", "heli", "unknown"


@dataclass
class Spectrogram:
    """Low-frequency, high-resolution spectrogram used for scoring.

    S is "brightness": dB above the per-frequency-bin median noise floor, clipped to >= 0.
    Shape (len(f), len(t)). `t` = frame-centre times in audio seconds, uniformly spaced.
    `f` = bin centre frequencies in Hz, uniformly spaced.
    """

    t: np.ndarray
    f: np.ndarray
    S: np.ndarray


@dataclass
class EventMeasurement:
    """One aircraft flyover measured on the spectrogram by fitting an IDEAL (straight, constant-speed)
    Doppler curve to the traced ridge. Ranges are deliberately generous."""

    t_cpa: float  # audio seconds at which the heard curve passes through f0 (= delayed CPA in audio time)
    f0: float  # Hz, source frequency of the tracked harmonic (curve midpoint)
    v: float  # best-fit aircraft speed
    v_min: float
    v_max: float
    d: float  # best-fit CPA slant distance
    d_min: float
    d_max: float
    t_start: float  # audio seconds; extent over which the curve is visible
    t_end: float
    ridge_t: np.ndarray = field(default_factory=lambda: np.empty(0))  # traced ridge, audio seconds
    ridge_f: np.ndarray = field(default_factory=lambda: np.empty(0))  # traced ridge, Hz
    t_cpa_tol: float = 5.0  # +/- seconds of uncertainty on t_cpa
    f0_tol_frac: float = 0.02  # +/- fractional uncertainty on f0


# Candidate tables are pandas DataFrames. Required columns:
#   two-event search : lat, lon, elev, icao1, icao2, tcpa1, tcpa2, d1, d2, v1, v2
#   single-event     : lat, lon, elev, icao1, tcpa1, d1, v1
# tcpaN = DELAYED CPA (unix s) of flight N at that point; dN = CPA slant range; vN = speed at CPA.
# Scoring appends: score1, (score2,) score, dt, f0_1, (f0_2)
#   dt = seconds added to audio time to get unix time, i.e. the recording start time implied
#        by the best alignment (unix_time = audio_time + dt).
