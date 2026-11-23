"""Tests for dopploc.audio on synthetic signals (self-contained: no other dopploc modules needed)."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from dopploc.audio import (
    compute_spectrogram,
    detect_events,
    fit_event,
    ideal_doppler_curve,
    load_audio,
    measure_event,
    plot_spectrogram,
    trace_ridge,
)

SR = 2000
C = 343.0
# (t_cpa, f0 of the fundamental, v, d, amplitudes of harmonics 1..n)
PLANES = [
    dict(t_cpa=110.0, f0=95.0, v=60.0, d=900.0, amps=(0.2, 0.12)),
    dict(t_cpa=250.0, f0=120.0, v=85.0, d=1800.0, amps=(0.14, 0.2, 0.1)),
]


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink-ish noise with unit RMS."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    x = np.fft.irfft(X / np.sqrt(np.maximum(f, 5.0)), n)
    return x / x.std()


def _synth(duration_s: float = 360.0, planes=PLANES, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duration_s * SR)
    t = np.arange(n) / SR
    x = _noise(n, rng)
    x += 0.3 * np.sin(2 * np.pi * 60 * t) + 0.2 * np.sin(2 * np.pi * 120 * t + 1.0)  # mains hum
    for p in planes:
        phase = 2 * np.pi * np.cumsum(ideal_doppler_curve(t, p["t_cpa"], p["f0"], p["v"], p["d"], C)) / SR
        # loudest near CPA, fading with range like a real flyover
        env = 1.0 / np.sqrt(1.0 + (p["v"] * (t - p["t_cpa"]) / (3 * p["d"])) ** 2)
        for h, a in enumerate(p["amps"], start=1):
            x += a * env * np.sin(h * phase + h)
    return x.astype(np.float32)


@pytest.fixture(scope="module")
def spec():
    return compute_spectrogram(_synth(), SR)


def test_ideal_curve_limits():
    f0, v, d, t_cpa = 100.0, 70.0, 800.0, 50.0
    assert ideal_doppler_curve(t_cpa, t_cpa, f0, v, d, C) == pytest.approx(f0, rel=1e-12)
    assert ideal_doppler_curve(t_cpa - 1e5, t_cpa, f0, v, d, C) == pytest.approx(f0 * C / (C - v), rel=1e-6)
    assert ideal_doppler_curve(t_cpa + 1e5, t_cpa, f0, v, d, C) == pytest.approx(f0 * C / (C + v), rel=1e-6)
    f = ideal_doppler_curve(np.linspace(-200, 300, 2001), t_cpa, f0, v, d, C)
    assert np.all(np.diff(f) < 0)  # strictly descending


def test_ideal_curve_matches_retarded_time_simulation():
    """Brute force: emit at t_e, hear at t_e + r/c; f = f0 * dt_e/dt_heard."""
    f0, v, d, t0 = 100.0, 90.0, 500.0, 20.0
    te = np.linspace(-40, 80, 200001)
    r = np.sqrt(d**2 + (v * (te - t0)) ** 2)
    th = te + r / C
    f_num = f0 * np.gradient(te, th)
    f = ideal_doppler_curve(th, t0 + d / C, f0, v, d, C)
    assert np.max(np.abs(f - f_num)[10:-10]) < 1e-3


def test_spectrogram_contract_and_hum_removed(spec):
    assert spec.S.shape == (len(spec.f), len(spec.t))
    assert spec.S.dtype == np.float32 and spec.S.min() >= 0.0
    assert spec.f[0] >= 40.0 and spec.f[-1] <= 400.0
    assert np.allclose(np.diff(spec.t), 0.5) and spec.t[0] == pytest.approx(2.0)
    assert np.allclose(np.diff(spec.f), 0.125)
    quiet = spec.t < 40  # before either aircraft is audible near the hum lines
    for hum in (60.0, 120.0):
        i = int(np.argmin(np.abs(spec.f - hum)))
        assert np.median(spec.S[i - 1 : i + 2, quiet]) < 1.5  # a raw 0.3-amplitude tone would be > 30 dB


def test_detect_events_finds_both_aircraft(spec):
    harmonics: list[list[float]] = []
    events = detect_events(spec, harmonics_out=harmonics)
    assert len(events) == 2
    assert [len(h) for h in harmonics] == [2, 3]  # every harmonic was seen, then merged
    for ev, p in zip(events, PLANES):
        h = round(ev.f0 / p["f0"])  # which harmonic was kept
        assert 1 <= h <= len(p["amps"])
        assert abs(ev.t_cpa - p["t_cpa"]) < 2.0
        assert abs(ev.f0 / (h * p["f0"]) - 1.0) < 0.005
        assert ev.v_min <= p["v"] <= ev.v_max
        assert ev.d_min <= p["d"] <= ev.d_max
        assert ev.v_min <= 0.8 * ev.v and ev.v_max >= 1.2 * ev.v
        assert ev.d_min <= 0.6 * ev.d and ev.d_max >= 1.6 * ev.d
        assert ev.t_start < p["t_cpa"] < ev.t_end and ev.t_end - ev.t_start >= 20.0
        assert ev.t_start == ev.ridge_t[0] and ev.t_end == ev.ridge_t[-1]
        model = ideal_doppler_curve(ev.ridge_t, p["t_cpa"], h * p["f0"], p["v"], p["d"], C)
        assert np.median(np.abs(ev.ridge_f - model)) < 0.3


def test_no_events_in_noise_and_hum():
    assert detect_events(compute_spectrogram(_synth(240.0, planes=(), seed=1), SR)) == []


def test_manual_measure_event(spec):
    p = PLANES[0]
    ev = measure_event(spec, 60.0, 160.0, 75.0, 118.0)
    assert abs(ev.t_cpa - p["t_cpa"]) < 2.0
    assert abs(ev.f0 / p["f0"] - 1.0) < 0.005
    assert ev.v_min <= p["v"] <= ev.v_max and ev.d_min <= p["d"] <= ev.d_max
    rt, rf = trace_ridge(spec, 60.0, 160.0, 75.0, 118.0)
    assert np.all(np.diff(rt) > 0) and rf.min() >= 75.0 - 0.2 and rf.max() <= 118.0 + 0.2


def test_fit_event_on_clean_ridge(spec):
    t = np.arange(0.0, 120.0, 0.5)
    ev = fit_event(spec, t, ideal_doppler_curve(t, 55.0, 140.0, 75.0, 1200.0, C))
    assert ev.t_cpa == pytest.approx(55.0, abs=0.1)
    assert ev.f0 == pytest.approx(140.0, rel=1e-3)
    assert ev.v == pytest.approx(75.0, rel=0.02)
    assert ev.d == pytest.approx(1200.0, rel=0.05)


def test_plot_spectrogram_writes_png(spec, tmp_path):
    out = tmp_path / "spec.png"
    t = np.linspace(60, 160, 50)
    plot_spectrogram(spec, events=detect_events(spec), curves=[(t, np.full_like(t, 100.0), "model")], path=str(out),
                     t_range=(40, 200), f_range=(50, 260))  # fmt: skip
    assert out.stat().st_size > 10_000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_audio_resamples_any_format(tmp_path):
    path = tmp_path / "tone.ogg"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=150:duration=6:sample_rate=44100", "-ac", "2", str(path)],
        check=True,
    )  # fmt: skip
    x, sr = load_audio(str(path), sr=SR)
    assert sr == SR and x.dtype == np.float32 and x.ndim == 1
    assert abs(len(x) - 6 * SR) < 0.1 * SR
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    assert np.fft.rfftfreq(len(x), 1 / SR)[np.argmax(spectrum)] == pytest.approx(150.0, abs=0.5)
    with pytest.raises(RuntimeError):
        load_audio(str(tmp_path / "missing.wav"))
