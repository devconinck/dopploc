"""physics.py: CPA geometry and exact (retarded-time) Doppler against independent computations."""
import numpy as np
import pytest

from dopploc.geo import lla_to_ecef, offset_latlon
from dopploc.physics import cpa, ideal_doppler, model_doppler, model_doppler_batch, track_ecef, track_model
from dopploc.types import Track

C = 343.0
T0 = 1.7e9
OBS = (40.0, -105.0, 1500.0)  # lat, lon, elevation


class Flight:
    """Analytic flight (constant speed, turn rate and climb rate) through a 'pass point'.

    At time `t_pass` the aircraft is `east`/`north` metres from `origin` at height `alt`, flying
    `heading` (deg, clockwise from north). `.dense` is the truth every 0.05 s; `.track` is the
    ADS-B-like Track (positions every 2-5 s).
    """

    def __init__(self, icao, t_pass, east, north, alt, heading, speed, turn=0.0, climb=0.0,
                 before=240.0, after=240.0, origin=OBS, seed=0, category="prop"):
        tau = np.arange(-before, after + 1e-9, 0.05)
        hdg = np.radians(heading + turn * tau)
        e = np.concatenate([[0.0], np.cumsum(0.5 * (np.sin(hdg[1:]) + np.sin(hdg[:-1])) * speed * 0.05)])
        n = np.concatenate([[0.0], np.cumsum(0.5 * (np.cos(hdg[1:]) + np.cos(hdg[:-1])) * speed * 0.05)])
        i_pass = int(round(before / 0.05))
        e, n = e - e[i_pass] + east, n - n[i_pass] + north
        lat, lon = offset_latlon(origin[0], origin[1], e, n)
        self.t, self.lat, self.lon, self.alt = t_pass + tau, lat, lon, alt + climb * tau
        self.xyz = lla_to_ecef(self.lat, self.lon, self.alt)
        rng = np.random.default_rng(seed)
        idx = np.cumsum(rng.integers(40, 101, size=len(tau) // 40))  # 2-5 s apart
        idx = np.concatenate([[0], idx[idx < len(tau)]])
        self.track = Track(icao, self.t[idx], lat[idx], lon[idx], self.alt[idx],
                           np.full(len(idx), float(speed)), "C172", category)

    def heard(self, obs, c=C):
        """Independent forward model: (arrival time, f/f0) from the dense truth, with the
        instantaneous frequency taken as d(emission time)/d(arrival time)."""
        r = np.linalg.norm(self.xyz - lla_to_ecef(*obs), axis=1)
        t_arr = self.t + r / c
        return t_arr, np.gradient(self.t, t_arr), r


def test_track_ecef_shapes():
    fl = Flight("aaa111", T0, 300.0, 0.0, 2100.0, 0.0, 55.0)
    t, xyz = track_ecef(fl.track)
    assert xyz.shape == (len(t), 3)
    assert np.all(np.diff(t) >= 2.0) and np.all(np.diff(t) <= 5.0)


def test_cpa_matches_brute_force_and_delay_identity():
    fl = Flight("aaa111", T0, 300.0, -100.0, 2100.0, 20.0, 55.0, turn=0.4, climb=1.0)
    lat, lon = offset_latlon(OBS[0], OBS[1], np.array([0.0, 150.0, -400.0]), np.array([0.0, 80.0, 250.0]))
    res = cpa(fl.track, lat, lon, np.full(3, OBS[2]), C)
    assert res.valid.all()
    np.testing.assert_allclose(res.delayed_t_cpa, res.t_cpa + res.slant / C, rtol=0, atol=1e-9)
    for i in range(3):
        r = np.linalg.norm(fl.xyz - lla_to_ecef(lat[i], lon[i], OBS[2]), axis=1)
        k = int(np.argmin(r))
        assert abs(res.t_cpa[i] - fl.t[k]) < 0.1
        assert abs(res.slant[i] - r[k]) < 1.0
        assert abs(res.speed[i] - np.hypot(55.0, 1.0)) < 0.3


def test_cpa_at_track_end_is_not_a_cpa():
    fl = Flight("aaa111", T0, 0.0, 0.0, 2100.0, 0.0, 55.0, before=60.0, after=60.0)
    lat, lon = offset_latlon(OBS[0], OBS[1], 0.0, 8000.0)  # beyond the northern end of the track
    res = cpa(fl.track, lat, lon, OBS[2])
    assert not res.valid[0] and np.isnan(res.slant[0])


def test_cpa_two_passes_selected_by_time():
    # circling (360 deg in 150 s, radius 1.3 km): the observer is passed once per revolution
    fl = Flight("aaa111", T0, 0.0, -500.0, 2100.0, 90.0, 55.0, turn=2.4, before=160.0, after=200.0)
    r = np.linalg.norm(fl.xyz - lla_to_ecef(*OBS), axis=1)
    minima = np.flatnonzero((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:])) + 1
    assert len(minima) >= 2
    for k in minima:
        res = cpa(fl.track, OBS[0], OBS[1], OBS[2], C, t_near=fl.t[k] + r[k] / C)
        assert abs(res.t_cpa[0] - fl.t[k]) < 0.1 and abs(res.slant[0] - r[k]) < 1.0
    best = cpa(fl.track, *OBS)
    assert abs(best.slant[0] - r[minima].min()) < 1.0


def test_straight_track_reproduces_ideal_curve():
    fl = Flight("aaa111", T0, 400.0, 0.0, 2000.0, 0.0, 60.0)
    res = cpa(fl.track, *OBS, C)
    t = res.delayed_t_cpa[0] + np.linspace(-40, 40, 401)
    f = model_doppler(fl.track, *OBS, t, f0=100.0, c=C)
    ideal = ideal_doppler(t, res.delayed_t_cpa[0], 100.0, res.speed[0], res.slant[0], C)
    assert np.max(np.abs(f - ideal)) < 0.02
    # the curve crosses f0 exactly at the delayed CPA
    assert abs(model_doppler(fl.track, *OBS, res.delayed_t_cpa, f0=100.0)[0] - 100.0) < 1e-3


def test_model_doppler_agrees_with_independent_forward_method():
    fl = Flight("aaa111", T0, 250.0, -100.0, 2000.0, 30.0, 65.0, turn=0.5, climb=-1.5)
    model = track_model(fl.track)
    # (a) same interpolated trajectory, retarded time handled by the forward (emission -> arrival) map
    t_e = np.arange(T0 - 60.0, T0 + 60.0, 0.01)
    t_arr = t_e + np.linalg.norm(model.position(t_e) - lla_to_ecef(*OBS), axis=1) / C
    f_fwd = 100.0 * np.gradient(t_e, t_arr)
    f = model_doppler(fl.track, *OBS, t_arr, f0=100.0, c=C)
    assert np.max(np.abs(f - f_fwd)[5:-5]) < 0.05
    # (b) analytic truth trajectory (includes the error of interpolating 2-5 s ADS-B samples)
    t_arr, ratio, _ = fl.heard(OBS)
    sel = (t_arr > T0 - 60) & (t_arr < T0 + 60)
    f = model_doppler(fl.track, *OBS, t_arr[sel], f0=100.0, c=C)
    assert np.max(np.abs(f - 100.0 * ratio[sel])) < 0.2


def test_naive_radial_velocity_curve_is_wrong():
    """Radial velocity at reception time, even shifted by the CPA delay, is not the heard curve."""
    fl = Flight("aaa111", T0, 600.0, 0.0, 2300.0, 0.0, 75.0)
    model = track_model(fl.track)
    res = cpa(fl.track, *OBS, C)
    t = res.delayed_t_cpa[0] + np.linspace(-30, 30, 301)
    exact = model_doppler(fl.track, *OBS, t, f0=100.0, c=C)
    te = t - res.slant[0] / C  # "just delay it"
    d = model.position(te) - lla_to_ecef(*OBS)
    vr = np.sum(d * model.velocity(te), axis=1) / np.linalg.norm(d, axis=1)
    naive = 100.0 * C / (C + vr)
    assert np.max(np.abs(naive - exact)) > 1.0


def test_model_doppler_nan_outside_track_and_batch_shape():
    fl = Flight("aaa111", T0, 300.0, 0.0, 2100.0, 0.0, 55.0, before=60.0, after=60.0)
    f = model_doppler(fl.track, *OBS, np.array([T0 - 500.0, T0, T0 + 500.0]), f0=100.0)
    assert np.isnan(f[0]) and np.isnan(f[2]) and np.isfinite(f[1])
    lat, lon = offset_latlon(OBS[0], OBS[1], np.array([0.0, 500.0]), np.array([0.0, 0.0]))
    t = T0 + np.linspace(-20, 20, 11)
    fb = model_doppler_batch(fl.track, lat, lon, np.full(2, OBS[2]), t, f0=100.0)
    assert fb.shape == (2, 11)
    np.testing.assert_allclose(fb[0], model_doppler(fl.track, *OBS, t, f0=100.0))
    per_obs = model_doppler_batch(fl.track, lat, lon, np.full(2, OBS[2]), np.stack([t, t + 1.0]), f0=100.0)
    np.testing.assert_allclose(per_obs[1], model_doppler(fl.track, lat[1], lon[1], OBS[2], t + 1.0, f0=100.0))


def test_data_gap_is_not_interpolated():
    fl = Flight("aaa111", T0, 300.0, 0.0, 2100.0, 0.0, 55.0)
    tr = fl.track
    keep = (tr.t < T0 - 50.0) | (tr.t > T0 + 50.0)  # 100 s hole around the pass
    gap = Track(tr.icao, tr.t[keep], tr.lat[keep], tr.lon[keep], tr.alt[keep], tr.gs[keep], tr.type_code, tr.category)
    assert not cpa(gap, *OBS).valid[0]
    assert np.isnan(model_doppler(gap, *OBS, np.array([T0 + 5.0]))[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
