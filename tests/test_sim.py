"""Tests for the synthetic ground-truth generator."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import hilbert

from dopploc import sim
from dopploc.geo import metres_per_degree

BBOX = (50.6, 3.8, 51.2, 4.8)
T0 = 1_760_000_000.0
C = 343.0


@pytest.fixture(scope="module")
def world():
    return sim.make_world(25, BBOX, T0, 1500.0, seed=3)


@pytest.fixture(scope="module")
def scenario():
    return sim.make_scenario(1)


def test_world_deterministic(world):
    again = sim.make_world(25, BBOX, T0, 1500.0, seed=3)
    other = sim.make_world(25, BBOX, T0, 1500.0, seed=4)
    for a, b in zip(world.tracks, again.tracks):
        assert a.icao == b.icao and a.type_code == b.type_code
        for name in ("t", "lat", "lon", "alt", "gs"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    assert [t.icao for t in world.tracks] != [t.icao for t in other.tracks]
    tracks = sim.make_tracks(25, BBOX, T0, 1500.0, seed=3)
    assert all(np.array_equal(a.lat, b.lat) for a, b in zip(tracks, world.tracks))


def test_audio_deterministic(world):
    tr = next(t for t in world.truths if t.category == "prop")
    i = len(tr.lat) // 2
    args = (world, tr.lat[i] + 0.01, tr.lon[i], 20.0, tr.t0 + i * tr.dt - 20.0, 40.0)
    a, b = sim.synth_recording(*args, seed=5), sim.synth_recording(*args, seed=5)
    assert a.dtype == np.float32 and len(a) == 80000
    assert np.array_equal(a, b)
    assert not np.array_equal(a, sim.synth_recording(*args, seed=6))


def test_track_invariants(world):
    assert len(world.tracks) == len(world.truths) == 25
    assert len({t.icao for t in world.tracks}) == 25
    assert {t.category for t in world.tracks} == {"prop", "jet"}
    for trk, tru in zip(world.tracks, world.truths):
        assert trk.icao == tru.icao == trk.icao.lower() and len(trk.icao) == 6
        n = len(trk.t)
        assert n > 10 and all(len(getattr(trk, k)) == n for k in ("lat", "lon", "alt", "gs"))
        dt = np.diff(trk.t)
        assert dt.min() >= 2.0 - 1e-3 and dt.max() <= 6.0 + 1e-3
        assert trk.t[0] >= T0 and trk.t[-1] <= T0 + 1500.0
        for k in ("t", "lat", "lon", "alt", "gs"):
            assert np.isfinite(getattr(trk, k)).all()
        assert (trk.lat >= BBOX[0]).all() and (trk.lat <= BBOX[2]).all()
        assert (trk.lon >= BBOX[1]).all() and (trk.lon <= BBOX[3]).all()
        v_lo, v_hi, a_lo, a_hi = (45, 130, 300, 3000) if trk.category == "prop" else (120, 250, 1500, 11000)
        assert trk.gs.min() >= v_lo - 0.1 and trk.gs.max() <= v_hi + 0.1
        assert trk.alt.min() >= a_lo - 4 and trk.alt.max() <= a_hi + 4
        assert np.allclose(trk.alt / (25 * sim.FT), np.round(trk.alt / (25 * sim.FT)), atol=1e-6)
        assert np.allclose(trk.lat, np.round(trk.lat, 5)) and np.allclose(trk.lon, np.round(trk.lon, 5))
        # reported ground speed agrees with speed derived from the reported positions
        m_lat, m_lon = metres_per_degree(trk.lat[0])
        dist = np.hypot(np.diff(trk.lat) * m_lat, np.diff(trk.lon) * m_lon).sum()
        assert dist / (trk.t[-1] - trk.t[0]) == pytest.approx(trk.gs.mean(), rel=0.03)
        if trk.category == "prop":
            assert 70 <= tru.f0 <= 140 and 3 <= len(tru.harm_amps) <= 5
    # flights are not perfectly straight
    assert any(np.ptp(td) > 10 for td in world.track_deg)


def _straight_world(v=60.0, f0=100.0, offset_e=600.0, height=500.0):
    """One prop flying due north at constant speed/altitude, passing the observer at T0 + 60 s."""
    obs = (51.0, 4.0, 30.0)
    m_lat, m_lon = metres_per_degree(obs[0])
    t = np.arange(0, 120.0, sim.TRUTH_DT)
    lat = obs[0] + v * (t - 60.0) / m_lat
    lon = np.full_like(t, obs[1] + offset_e / m_lon)
    tr = sim.Truth("abc123", T0, lat, lon, np.full_like(t, obs[2] + height), f0, np.array([1.0]), 0.0, "prop", "C172")
    return sim.SimWorld([], [tr]), obs


def test_doppler_matches_closed_form():
    f0, sr = 100.0, 2000
    world, obs = _straight_world(f0=f0)
    (ev,) = sim.heard_events(world, *obs, T0, 120.0, C)
    # geometry: CPA abeam the observer, slant = hypot(east offset, height)
    assert ev["range_cpa"] == pytest.approx(np.hypot(600.0, 500.0), rel=3e-3)
    assert ev["t_cpa"] == pytest.approx(T0 + 60.0, abs=0.05)
    assert ev["v_cpa"] == pytest.approx(60.0, rel=5e-3)
    assert ev["t_cpa_delayed"] == pytest.approx(ev["t_cpa"] + ev["range_cpa"] / C, abs=1e-6)
    assert ev["t_cpa_delayed_audio"] == pytest.approx(ev["t_cpa_delayed"] - T0, abs=1e-6)

    x = sim.synth_recording(world, *obs, T0, 120.0, sr, seed=0, c=C, background=False).astype(np.float64)
    phase = np.unwrap(np.angle(hilbert(x)))
    win = sr // 5
    f_inst = np.convolve(np.diff(phase) * sr / (2 * np.pi), np.ones(win) / win, mode="same")
    ta = (np.arange(len(f_inst)) + 0.5) / sr

    d, v = ev["range_cpa"], ev["v_cpa"]
    tau_a = ta - ev["t_cpa_audio"]  # arrival time relative to true CPA
    tau = (C * C * tau_a - C * np.sqrt(v * v * tau_a**2 + d * d * (1 - v * v / (C * C)))) / (C * C - v * v)
    v_r = v * v * tau / np.sqrt(d * d + v * v * tau * tau)
    f_theory = f0 * C / (C + v_r)

    keep = (ta > 14) & (ta < 112)
    assert np.ptp(f_theory[keep]) > 25  # a real Doppler swing is being tested
    assert np.abs(f_inst - f_theory)[keep].max() < 0.1
    # the heard curve crosses f0 exactly at the delayed CPA
    assert np.interp(ev["t_cpa_delayed_audio"], ta, f_inst) == pytest.approx(f0, abs=0.05)


def test_amplitude_falls_as_inverse_range():
    world, obs = _straight_world(v=50.0, offset_e=400.0, height=300.0)
    x = sim.synth_recording(world, *obs, T0, 120.0, 2000, background=False).astype(np.float64)
    (ev,) = sim.heard_events(world, *obs, T0, 120.0)
    env = np.abs(hilbert(x))
    ta = np.arange(len(x)) / 2000
    d, v = ev["range_cpa"], ev["v_cpa"]
    tau_a = ta - ev["t_cpa_audio"]
    tau = (C * C * tau_a - C * np.sqrt(v * v * tau_a**2 + d * d * (1 - v * v / (C * C)))) / (C * C - v * v)
    r = np.sqrt(d * d + v * v * tau * tau)
    keep = (ta > 14) & (ta < 112)
    assert r[keep].max() / r[keep].min() > 4
    prod = (env * r)[keep]  # constant apart from the slow source amplitude modulation
    parts = [p.mean() for p in np.array_split(prod, 4)]
    assert max(parts) / min(parts) < 1.25


def test_noise_level_and_faintness(scenario):
    x = scenario["audio"]
    assert x.dtype == np.float32 and len(x) == int(scenario["duration"] * scenario["sr"])
    assert np.abs(x).max() <= 1.0
    assert 0.03 < x.std() < 0.2
    tones = sim.synth_recording(
        scenario["world"], *scenario["observer"].values(), scenario["t_rec_start"], scenario["duration"],
        scenario["sr"], scenario["seed"], background=False,
    )
    assert 0 < tones.std() < 0.2 * x.std()  # tones are far below the broadband background


def test_scenario_two_events(scenario):
    sc = scenario
    assert 1800 <= sc["duration"] <= 2400
    ev = sc["events"]
    assert len(ev) == 2 and ev[0]["icao"] != ev[1]["icao"]
    for e in ev:
        assert 500 <= e["range_cpa"] <= 3000
        assert 0 < e["t_cpa_delayed_audio"] < sc["duration"]
        assert sc["world"].tracks[e["track_index"]].icao == e["icao"]
        assert sc["world"].tracks[e["track_index"]].category == "prop"
    assert ev[1]["t_cpa_delayed"] - ev[0]["t_cpa_delayed"] > 180
    o = sc["observer"]
    args = (sc["world"], o["lat"], o["lon"], o["elev"], sc["t_rec_start"], sc["duration"])
    assert sim.heard_events(*args) == ev
    # promised silence: only the two event aircraft ever come within the silence radius
    inr = sim._inrange_intervals(sc["world"], (o["lat"], o["lon"], o["elev"]), sc["t_rec_start"], sc["duration"],
                                 sc["c"], sc["silence_radius_m"])
    assert set(inr) == {e["track_index"] for e in ev}
    gap = [q for q in sc["quiet_intervals"] if ev[0]["t_cpa_delayed_audio"] < q[0] and q[1] < ev[1]["t_cpa_delayed_audio"]]
    assert len(gap) == 1 and gap[0][1] - gap[0][0] >= 170
    for a, b in sc["quiet_intervals"]:
        assert not any(a <= e["t_cpa_delayed_audio"] <= b for e in ev)
    # plenty of decoys, including the airport cluster
    assert len(sc["world"].tracks) == 240
    ap = sc["airport"]
    m_lat, m_lon = metres_per_degree(ap["lat"])
    close = sum(
        np.hypot((t.lat - ap["lat"]) * m_lat, (t.lon - ap["lon"]) * m_lon).min() < 3000 for t in sc["world"].tracks
    )
    assert close >= 40


def test_scenario_single_event_and_determinism():
    a = sim.make_scenario(2, two_events=False)
    b = sim.make_scenario(2, two_events=False)
    assert a["duration"] == 90.0 and len(a["events"]) == 1
    assert 500 <= a["events"][0]["range_cpa"] <= 2000
    assert 30 <= a["events"][0]["t_cpa_delayed_audio"] <= 65
    assert a["observer"] == b["observer"] and a["t_rec_start"] == b["t_rec_start"]
    assert a["events"] == b["events"]
    assert np.array_equal(a["audio"], b["audio"])


def test_save_load_roundtrip(scenario, tmp_path):
    sim.save_scenario(tmp_path / "sc", scenario)
    for name in ("tracks.parquet", "audio.wav", "truth.json", "event_truth.npz"):
        assert (tmp_path / "sc" / name).exists()
    back = sim.load_scenario(tmp_path / "sc")
    for k in ("seed", "two_events", "observer", "t_rec_start", "duration", "sr", "events", "quiet_intervals",
              "silence_radius_m", "bbox", "airport", "c", "snr_db"):
        assert back[k] == scenario[k], k
    assert np.abs(back["audio"] - scenario["audio"]).max() <= 1.0 / 32767
    w0, w1 = scenario["world"], back["world"]
    assert len(w0.tracks) == len(w1.tracks)
    for a, b in zip(w0.tracks, w1.tracks):
        assert (a.icao, a.type_code, a.category) == (b.icao, b.type_code, b.category)
        for name in ("t", "lat", "lon", "alt", "gs"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
    # dense truth of the heard aircraft survives, so the events can be recomputed from disk
    assert {t.icao for t in w1.truths} == {e["icao"] for e in scenario["events"]}
    o = back["observer"]
    again = sim.heard_events(w1, o["lat"], o["lon"], o["elev"], back["t_rec_start"], back["duration"])
    assert [e["t_cpa_delayed"] for e in again] == pytest.approx([e["t_cpa_delayed"] for e in scenario["events"]], abs=1e-6)


def test_write_wav_float(tmp_path):
    from scipy.io import wavfile

    x = (0.1 * np.sin(np.arange(2000) / 7.0)).astype(np.float32)
    sim.write_wav(tmp_path / "f.wav", x, 2000, pcm16=False)
    sr, y = wavfile.read(tmp_path / "f.wav")
    assert sr == 2000 and y.dtype == np.float32 and np.array_equal(x, y)
