"""search.py + score.py end to end on a synthetic scenario with planted decoys."""
from types import SimpleNamespace

import numpy as np
import pytest

from dopploc.geo import haversine, offset_latlon
from dopploc.score import modelled_curves, refine, score_candidates
from dopploc.search import find_candidates, lattice_index, lattice_key, lattice_latlon
from dopploc.types import EventMeasurement, Spectrogram

from test_physics import C, OBS, T0, Flight

ELEV = 1500.0
BBOX = (39.8, -105.25, 40.2, -104.75)
T_REC = T0  # unix time of audio t = 0
F0 = (98.0, 112.0)  # true source frequencies of the two flyovers


class FlatDEM:
    def elevation(self, lat, lon):
        return np.full(np.broadcast(np.asarray(lat), np.asarray(lon)).shape, ELEV)


def _site(east, north):
    lat, lon = offset_latlon(OBS[0], OBS[1], east, north)
    return float(lat), float(lon), ELEV


def _pair(site, t_base, names, lag=0.0, seed=0, vary=0.0):
    """Two flights passing `site`: the first heard ~80 s, the second ~210 s (+lag) after t_base.
    `vary` perturbs the geometry (still inside the measured ranges) so decoys are not exact clones."""
    a = Flight(names[0], t_base + 78.0, 300.0 + 90.0 * vary, 0.0, ELEV + 600.0, 10.0 + 35.0 * vary, 55.0 + 4.0 * vary,
               turn=0.3, climb=0.5, origin=site, seed=seed)
    b = Flight(names[1], t_base + 207.5 + lag, -350.0, 300.0 - 120.0 * vary, ELEV + 900.0, 250.0 - 30.0 * vary,
               70.0 - 5.0 * vary, turn=-0.25, origin=site, seed=seed + 1)
    return a, b


def _measure(flight, site, f0, t_err, f_err):
    """EventMeasurement as a human would read it off the spectrogram (generous ranges, small errors)."""
    t_arr, ratio, r = flight.heard(site)
    k = int(np.argmin(r))
    t_cpa = t_arr[k] - T_REC
    v = float(np.linalg.norm(flight.xyz[k + 20] - flight.xyz[k]) / (flight.t[k + 20] - flight.t[k]))
    ridge_t = np.arange(t_cpa - 18.0, t_cpa + 18.0, 0.5)
    ridge_f = f0 * np.interp(ridge_t + T_REC, t_arr, ratio)
    return EventMeasurement(
        t_cpa=t_cpa + t_err, f0=f0 * (1 + f_err), v=v, v_min=0.85 * v, v_max=1.15 * v,
        d=float(r[k]), d_min=0.6 * r[k], d_max=1.6 * r[k], t_start=t_cpa - 20.0, t_end=t_cpa + 20.0,
        ridge_t=ridge_t, ridge_f=ridge_f,
    )


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(7)
    true = _site(1234.0, -877.0)
    site_offset, site_silence = _site(-8000.0, 6000.0), _site(9000.0, -7000.0)
    fa, fb = _pair(true, T_REC, ("aaaaaa", "bbbbbb"))
    # decoy 1: right geometry, but the second aircraft comes 60 s too late -> offset filter
    fc, fd = _pair(site_offset, T_REC + 3600.0, ("cccccc", "dddddd"), lag=60.0, seed=10, vary=-1.0)
    # decoy 2: right geometry and offset, but a third aircraft passes in between -> silence filter
    fe, ff = _pair(site_silence, T_REC + 7200.0, ("eeeeee", "ffffff"), seed=20, vary=1.0)
    fg = Flight("999999", T_REC + 7200.0 + 150.0, 400.0, 0.0, ELEV + 500.0, 180.0, 60.0, origin=site_silence, seed=30)
    # decoy 3: over the true point at the time of event 1, but far too fast -> speed filter
    fh = Flight("888888", T_REC + 78.0, 250.0, 50.0, ELEV + 600.0, 15.0, 120.0, origin=true, seed=31)
    # a jet over the true point inside the quiet interval must NOT trigger the silence filter
    fj = Flight("777777", T_REC + 150.0, 100.0, 0.0, ELEV + 800.0, 90.0, 110.0, origin=true, seed=32, category="jet")
    flights = [fa, fb, fc, fd, fe, ff, fg, fh, fj]
    for n in range(25):  # unrelated traffic at other times of the day
        flights.append(Flight(f"{n:06x}", T_REC + rng.uniform(-20000, 20000), rng.uniform(-15e3, 15e3),
                              rng.uniform(-15e3, 15e3), ELEV + rng.uniform(300, 2500), rng.uniform(0, 360),
                              rng.uniform(40, 90), turn=rng.uniform(-0.3, 0.3), seed=100 + n))
    tracks = [fl.track for fl in flights]
    events = [_measure(fa, true, F0[0], 1.0, 0.004), _measure(fb, true, F0[1], -0.8, -0.003)]

    t = np.arange(0.1, 300.0, 0.2)
    f = np.arange(60.0, 140.0, 0.25)
    S = 1.5 * np.abs(rng.standard_normal((len(f), len(t))))
    for fl, f0 in ((fa, F0[0]), (fb, F0[1])):
        t_arr, ratio, r = fl.heard(true)
        curve = f0 * np.interp(t + T_REC, t_arr, ratio)
        audible = np.interp(t + T_REC, t_arr, r) < 3000.0
        S += 12.0 * audible * np.exp(-(((f[:, None] - curve[None, :]) / 0.6) ** 2))
    return SimpleNamespace(true=true, site_offset=site_offset, site_silence=site_silence, tracks=tracks,
                           events=events, spec=Spectrogram(t, f, S), dem=FlatDEM())


def _dist(df, site):
    return haversine(df["lat"].to_numpy(dtype=float), df["lon"].to_numpy(dtype=float), site[0], site[1])


def test_lattice_roundtrip():
    i, j = lattice_index(40.01234, -105.06789, 200.0)
    lat, lon = lattice_latlon(i, j, 200.0)
    assert haversine(lat, lon, 40.01234, -105.06789) < 142.0
    assert lattice_index(lat, lon, 200.0) == (i, j)
    assert lattice_key(i, j) != lattice_key(i, j + 1)


@pytest.fixture(scope="module")
def cands(world):
    return find_candidates(world.tracks, world.events, world.dem, BBOX)


def test_true_cell_is_retained(world, cands):
    key = lattice_key(*lattice_index(world.true[0], world.true[1], 200.0))
    rows = cands[(cands["cell"] == key) & (cands["icao1"] == "aaaaaa") & (cands["icao2"] == "bbbbbb")]
    assert len(rows) == 1
    row = rows.iloc[0]
    assert abs(row["elev"] - ELEV) < 1e-6
    assert world.tracks[int(row["trk1"])].icao == "aaaaaa" and world.tracks[int(row["trk2"])].icao == "bbbbbb"
    ev1, ev2 = world.events
    assert abs(row["tcpa1"] - (T_REC + ev1.t_cpa)) < 5.0  # delayed CPA, unix
    assert abs((row["tcpa2"] - row["tcpa1"]) - (ev2.t_cpa - ev1.t_cpa)) <= ev1.t_cpa_tol + ev2.t_cpa_tol
    assert ev1.d_min <= row["d1"] <= ev1.d_max and ev2.v_min <= row["v2"] <= ev2.v_max


def test_candidates_respect_every_filter(world, cands):
    ev1, ev2 = world.events
    assert cands["d1"].between(ev1.d_min, ev1.d_max).all() and cands["d2"].between(ev2.d_min, ev2.d_max).all()
    assert cands["v1"].between(ev1.v_min, ev1.v_max).all() and cands["v2"].between(ev2.v_min, ev2.v_max).all()
    off = (cands["tcpa2"] - cands["tcpa1"]) - (ev2.t_cpa - ev1.t_cpa)
    assert off.abs().max() <= ev1.t_cpa_tol + ev2.t_cpa_tol + 1e-6
    assert (cands["icao1"] != cands["icao2"]).all()


def test_offset_and_speed_decoys_are_removed(world, cands):
    # the pair can only match where the geometry makes up for the 60 s lag: far from the planted site
    decoy = cands[(cands["icao1"] == "cccccc") & (cands["icao2"] == "dddddd")]
    assert len(decoy) == 0 or _dist(decoy, world.site_offset).min() > 1000.0
    assert not (cands["icao1"] == "888888").any()
    # with a tolerance wide enough for the 60 s lag the offset decoy does come back
    loose = find_candidates(world.tracks, world.events, world.dem, BBOX, offset_tol=70.0)
    hit = loose[(loose["icao1"] == "cccccc") & (loose["icao2"] == "dddddd")]
    assert len(hit) and _dist(hit, world.site_offset).min() < 150.0


def test_silence_filter_removes_decoy_only(world, cands):
    decoy = (cands["icao1"] == "eeeeee") & (cands["icao2"] == "ffffff")
    assert _dist(cands[decoy], world.site_silence).min() < 150.0  # present without the filter
    quiet = find_candidates(world.tracks, world.events, world.dem, BBOX, quiet_intervals=[(110.0, 180.0)])
    left = quiet[(quiet["icao1"] == "eeeeee") & (quiet["icao2"] == "ffffff")]
    assert len(left) == 0 or _dist(left, world.site_silence).min() > 500.0
    true_pair = quiet[(quiet["icao1"] == "aaaaaa") & (quiet["icao2"] == "bbbbbb")]
    assert _dist(true_pair, world.true).min() < 142.0  # the jet in the quiet interval is ignored
    assert len(quiet) < len(cands)


def test_tiling_does_not_change_the_result(world, cands):
    small = find_candidates(world.tracks, world.events, world.dem, BBOX, tile_cells=64)
    cols = ["cell", "trk1", "trk2", "tcpa1"]
    a = cands.sort_values(cols).reset_index(drop=True)
    b = small.sort_values(cols).reset_index(drop=True)
    assert len(a) == len(b)
    np.testing.assert_array_equal(a["cell"].to_numpy(), b["cell"].to_numpy())
    np.testing.assert_allclose(a["tcpa2"].to_numpy(), b["tcpa2"].to_numpy(), atol=1e-6)


def test_candidates_agree_with_direct_cpa(world, cands):
    """Stage-1 hits equal physics.cpa evaluated at the same points (independent code path)."""
    from dopploc.physics import cpa

    sub = cands[cands["icao1"] == "aaaaaa"].head(200)
    res = cpa(world.tracks[0], sub["lat"].to_numpy(), sub["lon"].to_numpy(), sub["elev"].to_numpy(), C,
              t_near=sub["tcpa1"].to_numpy())
    np.testing.assert_allclose(res.delayed_t_cpa, sub["tcpa1"].to_numpy(), atol=1e-3)
    np.testing.assert_allclose(res.slant, sub["d1"].to_numpy(), atol=0.05)


def test_stage1_is_complete_against_brute_force(world):
    """Every lattice cell whose CPA to flight A satisfies the event ranges is found, and no other."""
    from dopploc.physics import cpa

    ev = world.events[0]
    box = (world.true[0] - 0.03, world.true[1] - 0.04, world.true[0] + 0.03, world.true[1] + 0.04)
    got = find_candidates(world.tracks[:1], [ev], world.dem, box, t_rec_start=T_REC, t_rec_tol=40.0)
    (i0, i1), (j0, j1) = (lattice_index(np.array([box[0], box[2]]), np.array([box[1], box[3]]), 200.0)[k] for k in (0, 1))
    ii, jj = (g.ravel() for g in np.meshgrid(np.arange(i0 - 1, i1 + 2), np.arange(j0 - 3, j1 + 4), indexing="ij"))
    lat, lon = lattice_latlon(ii, jj, 200.0)
    inside = (lat >= box[0]) & (lat <= box[2]) & (lon >= box[1]) & (lon <= box[3])
    ii, jj, lat, lon = ii[inside], jj[inside], lat[inside], lon[inside]
    res = cpa(world.tracks[0], lat, lon, np.full(len(lat), ELEV), C)
    ok = (res.valid & (res.slant >= ev.d_min) & (res.slant <= ev.d_max) & (res.speed >= ev.v_min)
          & (res.speed <= ev.v_max) & (np.abs(res.delayed_t_cpa - (T_REC + ev.t_cpa)) <= 40.0 + ev.t_cpa_tol))
    assert ok.sum() > 150
    assert set(lattice_key(ii[ok], jj[ok]).tolist()) == set(got["cell"].tolist())


def test_score_and_refine_locate_the_recorder(world, cands):
    scored = score_candidates(cands, world.tracks, world.spec, world.events)
    assert {"score1", "score2", "score", "dt", "f0_1", "f0_2"} <= set(scored.columns)
    pairs = scored.sort_values("score", ascending=False).drop_duplicates(["icao1", "icao2"]).head(3)
    assert ("aaaaaa", "bbbbbb") in set(zip(pairs["icao1"], pairs["icao2"]))  # coarse grid: only roughly right
    best, heat = refine(scored, world.tracks, world.spec, world.events, world.dem, top_pairs=5)
    win = best.iloc[0]
    assert (win["icao1"], win["icao2"]) == ("aaaaaa", "bbbbbb")
    assert best["score"].is_monotonic_decreasing
    assert not best.duplicated(["icao1", "icao2"]).any()
    assert haversine(win["lat"], win["lon"], world.true[0], world.true[1]) < 100.0
    assert abs(win["dt"] - T_REC) < 1.0  # implied recording start
    assert abs(win["f0_1"] / F0[0] - 1) < 0.004 and abs(win["f0_2"] / F0[1] - 1) < 0.004
    assert win["score"] >= scored["score"].max() - 1e-9
    grid = heat[("aaaaaa", "bbbbbb")]
    assert {"lat", "lon", "score"} <= set(grid.columns) and len(grid) % (25 * 25) == 0 and len(grid) > 0
    # curves for plotting follow the painted ridges
    for (t_audio, f, label), ev, f0 in zip(modelled_curves(win, world.tracks, world.spec, world.events), world.events, F0):
        truth = np.interp(t_audio, ev.ridge_t, ev.ridge_f)
        inside = (t_audio > ev.ridge_t[0]) & (t_audio < ev.ridge_t[-1])
        assert np.max(np.abs(f - truth)[inside]) < 1.0 and "event" in label


def test_locked_offset_penalises_inconsistent_second_event(world, cands):
    """Shift flight B's whole track by 25 s: geometry unchanged, offset wrong -> score2 drops, because
    event 2 is placed by the shared dt and cannot slide to where its curve was painted."""
    from dopploc.types import Track

    tr = world.tracks[1]
    late = Track(tr.icao, tr.t + 25.0, tr.lat, tr.lon, tr.alt, tr.gs, tr.type_code, tr.category)
    tracks = [world.tracks[0], late] + list(world.tracks[2:])
    sub = cands[(cands["icao1"] == "aaaaaa") & (cands["icao2"] == "bbbbbb")]
    sub = sub[_dist(sub, world.true) < 142.0]
    good = score_candidates(sub, world.tracks, world.spec, world.events).iloc[0]
    bad = score_candidates(sub, tracks, world.spec, world.events).iloc[0]
    assert abs(bad["score1"] - good["score1"]) < 0.15 * good["score1"]
    assert bad["score2"] < 0.7 * good["score2"]


def test_ridge_metric(world, cands):
    scored = score_candidates(cands, world.tracks, world.spec, world.events, metric="ridge")
    best, _ = refine(scored, world.tracks, world.spec, world.events, world.dem, top_pairs=3, metric="ridge")
    assert haversine(best.iloc[0]["lat"], best.iloc[0]["lon"], world.true[0], world.true[1]) < 100.0


def test_single_event_known_time(world):
    ev = world.events[0]
    with pytest.raises(ValueError):
        find_candidates(world.tracks, [ev], world.dem, BBOX)
    one = find_candidates(world.tracks, [ev], world.dem, BBOX, t_rec_start=T_REC + 1.5, t_rec_tol=3.0)
    assert list(one.columns) == ["lat", "lon", "elev", "icao1", "tcpa1", "d1", "v1", "trk1", "cell"]
    assert set(one["icao1"]) == {"aaaaaa"}  # the fast decoy and everything at other times is gone
    assert (one["tcpa1"] - (T_REC + 1.5 + ev.t_cpa)).abs().max() <= 3.0 + ev.t_cpa_tol
    assert _dist(one, world.true).min() < 142.0
    # stage 2 with the recording start known to 0.5 s (the along-track position is only as good as that)
    known = dict(t_rec_start=T_REC + 0.3, t_rec_tol=0.5)
    scored = score_candidates(one, world.tracks, world.spec, [ev], **known)
    assert {"score1", "score", "dt", "f0_1"} <= set(scored.columns) and "score2" not in scored.columns
    best, heat = refine(scored, world.tracks, world.spec, [ev], world.dem, **known)
    win = best.iloc[0]
    assert win["icao1"] == "aaaaaa" and ("aaaaaa",) in heat
    assert haversine(win["lat"], win["lon"], world.true[0], world.true[1]) < 100.0
    assert abs(win["dt"] - (T_REC + 0.3)) <= 0.5 + 0.11


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
