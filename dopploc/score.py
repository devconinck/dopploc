"""Stage 2: score candidates by laying the exact modelled Doppler curves over the spectrogram.

For a candidate point the heard curve of each flight is modelled from the real geometry
(`physics.heard_ratio`, retarded time solved exactly). The curves are placed in the audio with
unix = audio + dt, dt = (tcpa1 - ev1.t_cpa) + delta. delta is swept over +/- ev1.t_cpa_tol and is
SHARED by both events ("locked"): event 2 sits wherever the flight geometry puts it, so a wrong
inter-event offset lowers score2. Each event's f0 is swept independently over +/- f0_tol_frac.
The reported alignment maximises score1 + score2 over the shared delta.
"""
from __future__ import annotations

import math
import sys
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit, prange

from .geo import haversine, lla_to_ecef, offset_latlon
from .physics import _cpa_kernel, heard_ratio, model_doppler
from .search import Nodes, build_nodes
from .types import SPEED_OF_SOUND, EventMeasurement, Spectrogram, Track

_MAX_SAMPLES = 256  # per event; spectrogram frames inside the event window are strided down to this
_CURVE_STEP = 0.1  # s, resolution at which a modelled curve is tabulated before interpolation


@njit(cache=True, parallel=True)
def _score_kernel(obs, dt0, a, b, ta, P, V, ok, mdt, c,
                  cols, col_f0, col_df, samp_t, samp_f, samp_off, f0s, f0_off,
                  deltas, d_lo, d_hi, g_t0, g_n, g_step, ridge, sigma, out):
    """out[i] = (delta, score_e..., f0_e...) for candidate i. See module docstring.
    Only shifts with d_lo[i] <= delta <= d_hi[i] are tried (all scores 0 if there is none).

    cols   : (sum J_e, nf) spectrogram columns time-interpolated at the sample times (brightness).
    samp_t : audio sample times, samp_f: ridge frequencies (ridge metric); event e owns
             samp_off[e]:samp_off[e+1]. f0s/f0_off: trial source frequencies per event.
    Curve of event e is tabulated at audio times g_t0[e] + q * g_step, q < g_n[e], for delta = 0.
    """
    ne = len(g_n)
    nk = len(deltas)
    nf = cols.shape[1]
    for i in prange(obs.shape[0]):
        ox, oy, oz = obs[i, 0], obs[i, 1], obs[i, 2]
        best = np.full((ne, nk), -1.0)
        best_f = np.zeros((ne, nk))
        for e in range(ne):
            curve = np.empty(g_n[e])
            for q in range(g_n[e]):
                curve[q] = heard_ratio(P, V, ok, a[i, e], b[i, e], ta[i, e], mdt, ox, oy, oz, c,
                                       dt0[i] + g_t0[e] + q * g_step)
            j0, j1 = samp_off[e], samp_off[e + 1]
            ratio = np.empty(j1 - j0)
            for k in range(nk):
                if deltas[k] < d_lo[i] or deltas[k] > d_hi[i]:
                    continue
                for j in range(j0, j1):
                    x = (samp_t[j] + deltas[k] - g_t0[e]) / g_step
                    q = int(x)
                    if x < 0.0 or q >= g_n[e] - 1:
                        ratio[j - j0] = np.nan
                    else:
                        ratio[j - j0] = curve[q] + (x - q) * (curve[q + 1] - curve[q])
                for m in range(f0_off[e], f0_off[e + 1]):
                    acc = 0.0
                    for j in range(j0, j1):
                        f = f0s[m] * ratio[j - j0]
                        if math.isnan(f):
                            continue
                        if ridge:
                            z = (f - samp_f[j]) / sigma
                            acc += math.exp(-z * z)
                        else:
                            y = (f - col_f0) / col_df
                            if y < 0.0 or y > nf - 1:
                                continue
                            p = min(int(y), nf - 2)
                            acc += cols[j, p] + (y - p) * (cols[j, p + 1] - cols[j, p])
                    acc /= j1 - j0
                    if acc > best[e, k]:
                        best[e, k] = acc
                        best_f[e, k] = f0s[m]
        kb, tb = 0, -1.0
        for k in range(nk):  # deltas are ordered by |delta|, so ties keep the smallest shift
            if deltas[k] < d_lo[i] or deltas[k] > d_hi[i]:
                continue
            tot = 0.0
            for e in range(ne):
                tot += best[e, k]
            if tot > tb:
                kb, tb = k, tot
        out[i, 0] = deltas[kb] if tb >= 0.0 else 0.0
        for e in range(ne):
            out[i, 1 + e] = max(best[e, kb], 0.0)
            out[i, 1 + ne + e] = best_f[e, kb] if tb >= 0.0 else f0s[(f0_off[e] + f0_off[e + 1]) // 2]


class Scorer:
    """Pre-computed spectrogram samples and track nodes for scoring many points."""

    def __init__(self, tracks: Sequence[Track], track_ids, spec: Spectrogram, events: Sequence[EventMeasurement],
                 metric: str = "brightness", c: float = SPEED_OF_SOUND, ridge_sigma_hz: float = 1.0,
                 dt_step: float | None = None, t_rec_start: float | None = None, t_rec_tol: float | None = None):
        if metric not in ("brightness", "ridge"):
            raise ValueError(f"unknown metric {metric!r}")
        self.events, self.c, self.ridge, self.sigma = list(events), float(c), metric == "ridge", float(ridge_sigma_hz)
        self.nodes: Nodes = build_nodes(tracks, only=sorted({int(i) for i in track_ids}))
        st, sf = np.asarray(spec.t, float), np.asarray(spec.f, float)
        hop, df = float(st[1] - st[0]), float(sf[1] - sf[0])
        S = np.asarray(spec.S, dtype=np.float32)
        samp_t, samp_f, cols, f0s = [], [], [], []
        for ev in events:
            if self.ridge:
                m = (ev.ridge_t >= ev.t_start) & (ev.ridge_t <= ev.t_end)
                if not m.any():
                    raise ValueError("metric='ridge' needs ridge_t/ridge_f inside [t_start, t_end]")
                t_s, f_s = np.asarray(ev.ridge_t, float)[m], np.asarray(ev.ridge_f, float)[m]
                col = np.zeros((len(t_s), 2), np.float32)
            else:
                idx = np.flatnonzero((st >= ev.t_start) & (st <= ev.t_end))
                if len(idx) == 0:
                    raise ValueError("event window [t_start, t_end] contains no spectrogram frame")
                idx = idx[:: max(1, math.ceil(len(idx) / _MAX_SAMPLES))]
                t_s, f_s, col = st[idx], np.zeros(len(idx)), S[:, idx].T
            samp_t.append(t_s), samp_f.append(f_s), cols.append(col)
            n_f = min(max(int(math.ceil(ev.f0_tol_frac * ev.f0 / (0.5 * df))), 0), 40)
            f0s.append(ev.f0 * (1.0 + ev.f0_tol_frac * (np.arange(-n_f, n_f + 1) / max(n_f, 1))))
        self.samp_off = np.concatenate([[0], np.cumsum([len(x) for x in samp_t])]).astype(np.int64)
        self.f0_off = np.concatenate([[0], np.cumsum([len(x) for x in f0s])]).astype(np.int64)
        self.samp_t, self.samp_f = np.concatenate(samp_t), np.concatenate(samp_f)
        self.cols, self.f0s = np.ascontiguousarray(np.concatenate(cols)), np.concatenate(f0s)
        self.col_f0, self.col_df = float(sf[0]), df
        tol = float(events[0].t_cpa_tol)
        step = max(hop, 0.1) if dt_step is None else float(dt_step)
        n_k = int(math.floor(tol / step + 1e-9))
        deltas = step * np.arange(-n_k, n_k + 1)
        self.deltas = deltas[np.argsort(np.abs(deltas), kind="stable")]
        self.t_rec = None if t_rec_start is None else (float(t_rec_start), max(t_rec_tol or 0.0, 0.5 * step) + 1e-9)
        self.g_step = min(_CURVE_STEP, step)
        self.g_t0 = np.array([x.min() - tol - self.g_step for x in samp_t])
        self.g_n = np.array([int(math.ceil((x.max() - x.min() + 2 * tol) / self.g_step)) + 4 for x in samp_t],
                            dtype=np.int64)

    def score(self, lat, lon, elev, tcpa1, trk: np.ndarray) -> np.ndarray:
        """Score points. `trk` is (n, n_events) track indices, `tcpa1` the delayed CPA (unix s) of
        flight 1 at each point. Returns (n, 2 + 2*n_events): dt, score, score_e..., f0_e..."""
        ne = len(self.events)
        nd = self.nodes
        trk = np.asarray(trk, dtype=np.int64).reshape(-1, ne)
        a, b = nd.off[trk], nd.off[trk + 1]
        ta = np.where(b > a, nd.t[np.minimum(a, len(nd.t) - 1)], np.nan) if len(nd.t) else np.full(a.shape, np.nan)
        obs = np.ascontiguousarray(lla_to_ecef(lat, lon, elev).reshape(-1, 3))
        dt0 = np.ascontiguousarray(np.asarray(tcpa1, float) - self.events[0].t_cpa)
        raw = np.empty((len(obs), 1 + 2 * ne))
        d_lo, d_hi = np.full(len(obs), -np.inf), np.full(len(obs), np.inf)
        if self.t_rec is not None:  # known recording start: dt = dt0 + delta must stay within its tolerance
            d_lo, d_hi = self.t_rec[0] - self.t_rec[1] - dt0, self.t_rec[0] + self.t_rec[1] - dt0
        _score_kernel(obs, dt0, a, b, ta, nd.P, nd.V, nd.ok, nd.dt, self.c, self.cols, self.col_f0, self.col_df,
                      self.samp_t, self.samp_f, self.samp_off, self.f0s, self.f0_off, self.deltas, d_lo, d_hi, self.g_t0,
                      self.g_n, self.g_step, self.ridge, self.sigma, raw)
        return np.column_stack([dt0 + raw[:, 0], raw[:, 1:1 + ne].sum(axis=1), raw[:, 1:]])

    def cpa_near(self, ti: int, lat, lon, elev, t_near, window: float = 30.0) -> np.ndarray:
        """(n, 3) delayed CPA time, slant, speed of track `ti` at points, for the pass near `t_near`."""
        nd = self.nodes
        a, b = int(nd.off[ti]), int(nd.off[ti + 1])
        obs = np.ascontiguousarray(lla_to_ecef(lat, lon, elev).reshape(-1, 3))
        out = np.full((len(obs), 3), np.nan)
        if b - a >= 2:
            tn = np.broadcast_to(np.asarray(t_near, float), len(obs)).copy()
            _cpa_kernel(nd.P[a:b], nd.V[a:b], nd.ok[a:b], nd.t[a], nd.dt, obs, self.c, tn, float(window), out)
            out[:, 0] += out[:, 1] / self.c
        return out


def resolve_tracks(cands: pd.DataFrame, tracks: Sequence[Track], n: int) -> np.ndarray:
    """Track list positions for event `n` (1-based): the `trk{n}` column if present, otherwise the
    leg with matching icao whose time span contains (or is nearest to) tcpa{n}."""
    if f"trk{n}" in cands.columns:
        return cands[f"trk{n}"].to_numpy(dtype=np.int64)
    legs: dict[str, list[int]] = {}
    for i, tr in enumerate(tracks):
        legs.setdefault(tr.icao, []).append(i)
    out = np.empty(len(cands), dtype=np.int64)
    for r, (icao, t) in enumerate(zip(cands[f"icao{n}"], cands[f"tcpa{n}"])):
        out[r] = min(legs[icao], key=lambda i: max(tracks[i].t[0] - t, t - tracks[i].t[-1], 0.0))
    return out


def _add_scores(df: pd.DataFrame, res: np.ndarray, ne: int) -> pd.DataFrame:
    df = df.copy()
    df["score1"] = res[:, 2]
    if ne == 2:
        df["score2"] = res[:, 3]
    df["score"], df["dt"], df["f0_1"] = res[:, 1], res[:, 0], res[:, 2 + ne]
    if ne == 2:
        df["f0_2"] = res[:, 3 + ne]
    return df


def score_candidates(
    cands: pd.DataFrame,
    tracks: Sequence[Track],
    spec: Spectrogram,
    events: Sequence[EventMeasurement],
    *,
    metric: str = "brightness",
    c: float = SPEED_OF_SOUND,
    progress: bool = False,
    ridge_sigma_hz: float = 1.0,
    dt_step: float | None = None,
    t_rec_start: float | None = None,
    t_rec_tol: float | None = None,
) -> pd.DataFrame:
    """Append score1, (score2,) score, dt, f0_1, (f0_2) to a candidate table (see module docstring).

    metric="brightness": mean spectrogram brightness sampled along the modelled curve inside each
    event's [t_start, t_end] (samples outside the spectrogram band or the track count as 0).
    metric="ridge": mean of exp(-((f_model - ridge_f) / ridge_sigma_hz)^2) over the traced ridge.
    `t_rec_start` (unix s of audio t=0, known to +/- `t_rec_tol`) restricts the alignment to
    |dt - t_rec_start| <= t_rec_tol; candidates that cannot satisfy it score 0. Use it in
    single-event mode: without it the position along the track is only fixed to v * t_cpa_tol.
    """
    ne = len(events)
    trk = np.stack([resolve_tracks(cands, tracks, e + 1) for e in range(ne)], axis=1)
    out = cands.copy()
    for e in range(ne):
        out[f"trk{e + 1}"] = trk[:, e]
    if len(cands) == 0:
        return _add_scores(out, np.empty((0, 2 + 2 * ne)), ne)
    scorer = Scorer(tracks, np.unique(trk), spec, events, metric, c, ridge_sigma_hz, dt_step, t_rec_start, t_rec_tol)
    res = np.empty((len(cands), 2 + 2 * ne))
    lat, lon, elev, tcpa1 = (cands[k].to_numpy(dtype=float) for k in ("lat", "lon", "elev", "tcpa1"))
    chunk = 200_000
    for s in range(0, len(cands), chunk):
        sl = slice(s, s + chunk)
        res[sl] = scorer.score(lat[sl], lon[sl], elev[sl], tcpa1[sl], trk[sl])
        if progress:
            print(f"[score] {min(s + chunk, len(cands))}/{len(cands)}", file=sys.stderr, flush=True)
    return _add_scores(out, res, ne)


def _eval_points(scorer: Scorer, dem, pts: pd.DataFrame, ne: int) -> pd.DataFrame:
    """Elevation, per-flight CPA and scores for arbitrary points (columns lat, lon, trk*, tcpa* refs)."""
    pts = pts.reset_index(drop=True)
    pts["elev"] = np.asarray(dem.elevation(pts["lat"].to_numpy(), pts["lon"].to_numpy()), dtype=float)
    for e in range(ne):
        s = str(e + 1)
        res = np.full((len(pts), 3), np.nan)
        for ti, idx in pts.groupby("trk" + s).indices.items():
            p = pts.iloc[idx]
            res[idx] = scorer.cpa_near(int(ti), p["lat"].to_numpy(), p["lon"].to_numpy(), p["elev"].to_numpy(),
                                       p["tcpa" + s].to_numpy())
        pts["tcpa" + s], pts["d" + s], pts["v" + s] = res[:, 0], res[:, 1], res[:, 2]
    pts = pts[np.isfinite(pts["elev"]) & np.isfinite(pts["tcpa1"])].reset_index(drop=True)
    trk = np.stack([pts[f"trk{e + 1}"].to_numpy(dtype=np.int64) for e in range(ne)], axis=1)
    res = scorer.score(pts["lat"].to_numpy(), pts["lon"].to_numpy(), pts["elev"].to_numpy(),
                       pts["tcpa1"].to_numpy(), trk)
    return _add_scores(pts, res, ne)


def refine(
    cands_scored: pd.DataFrame,
    tracks: Sequence[Track],
    spec: Spectrogram,
    events: Sequence[EventMeasurement],
    dem,
    *,
    top_pairs: int = 20,
    step_m: float = 100.0,
    fine_step_m: float = 25.0,
    fine_half_m: float = 300.0,
    max_cells_per_pair: int = 200,
    seeds_per_pair: int = 3,
    metric: str = "brightness",
    c: float = SPEED_OF_SOUND,
    progress: bool = False,
    ridge_sigma_hz: float = 1.0,
    dt_step: float | None = None,
    t_rec_start: float | None = None,
    t_rec_tol: float | None = None,
) -> tuple[pd.DataFrame, dict[tuple, pd.DataFrame]]:
    """Refine the best flight pairs to a final location each.

    Pairs are (icao1, icao2) (or (icao1,) with one event), ranked by their best coarse score. For the
    `top_pairs` best: (1) the pair's best `max_cells_per_pair` cells are re-scored on a `step_m`
    grid (each cell plus its 8 neighbours at +/- step_m); (2) a `fine_step_m` grid over
    +/- `fine_half_m` is scored around the best of those points and around the next-best ones
    lying more than `fine_half_m` away from an already chosen one (`seeds_per_pair` patches in
    total - the score surface is multi-modal, e.g. mirror images across a track); the argmax
    over all of it is the pair's location.

    `t_rec_start` / `t_rec_tol` as in `score_candidates`.

    Returns (best, heatmaps): `best` has one row per pair sorted by score descending (candidate
    columns + scores); `heatmaps[pair]` holds the pair's fine-grid patches as one DataFrame (lat, lon, score, ...).
    """
    ne = len(events)
    keys = [f"icao{e + 1}" for e in range(ne)]
    trk_cols = [f"trk{e + 1}" for e in range(ne)]
    tcpa_cols = [f"tcpa{e + 1}" for e in range(ne)]
    if len(cands_scored) == 0:
        return cands_scored.copy(), {}
    df = cands_scored.copy()
    for e in range(ne):
        df[trk_cols[e]] = resolve_tracks(df, tracks, e + 1)
    df = df.sort_values("score", ascending=False, kind="stable")
    top = df.drop_duplicates(keys).head(top_pairs)[keys]
    df = df.merge(top, on=keys).groupby(keys, sort=False).head(max_cells_per_pair)
    scorer = Scorer(tracks, np.unique(df[trk_cols].to_numpy()), spec, events, metric, c, ridge_sigma_hz, dt_step,
                    t_rec_start, t_rec_tol)

    # (1) step_m neighbourhood of the surviving cells
    off = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=float) * step_m
    base = df[["lat", "lon"] + keys + trk_cols + tcpa_cols].iloc[np.repeat(np.arange(len(df)), len(off))].copy()
    east, north = np.tile(off[:, 0], len(df)), np.tile(off[:, 1], len(df))
    base["lat"], base["lon"] = offset_latlon(base["lat"].to_numpy(), base["lon"].to_numpy(), east, north)
    base["_la"], base["_lo"] = base["lat"].round(5), base["lon"].round(5)
    base = base.drop_duplicates(["_la", "_lo"] + trk_cols).drop(columns=["_la", "_lo"])
    mid = _eval_points(scorer, dem, base, ne)
    if progress:
        print(f"[refine] {len(top)} pairs, {len(mid)} points at {step_m:g} m", file=sys.stderr, flush=True)
    mid = mid.sort_values("score", ascending=False, kind="stable")
    seeds = []
    for _, grp in mid.groupby(keys, sort=False):
        lat, lon = grp["lat"].to_numpy(), grp["lon"].to_numpy()
        chosen: list[int] = []
        for r in range(len(grp)):
            if len(chosen) == seeds_per_pair:
                break
            if all(haversine(lat[r], lon[r], lat[q], lon[q]) > fine_half_m for q in chosen):
                chosen.append(r)
        seeds.append(grp.iloc[chosen])
    mid = pd.concat(seeds)

    # (2) fine grid around each pair's best point
    n_side = int(round(fine_half_m / fine_step_m))
    ax = fine_step_m * np.arange(-n_side, n_side + 1)
    gx, gy = (g.ravel() for g in np.meshgrid(ax, ax))
    fine = mid[["lat", "lon"] + keys + trk_cols + tcpa_cols].iloc[np.repeat(np.arange(len(mid)), len(gx))].copy()
    fine["lat"], fine["lon"] = offset_latlon(fine["lat"].to_numpy(), fine["lon"].to_numpy(),
                                             np.tile(gx, len(mid)), np.tile(gy, len(mid)))
    fine = _eval_points(scorer, dem, fine, ne)
    heatmaps = {tuple(k) if isinstance(k, tuple) else (k,): g.drop(columns=keys).reset_index(drop=True)
                for k, g in fine.groupby(keys if ne > 1 else keys[0], sort=False)}
    best = pd.concat([fine, mid]).sort_values("score", ascending=False, kind="stable").drop_duplicates(keys)
    return best.reset_index(drop=True), heatmaps


def modelled_curves(
    row, tracks: Sequence[Track], spec: Spectrogram, events: Sequence[EventMeasurement], c: float = SPEED_OF_SOUND
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Modelled heard curves of a candidate row as (t_audio, f_hz, label) per event, on the
    spectrogram frames inside each event window. Uses the row's dt / f0_n if it has been scored."""
    one = pd.DataFrame([dict(row)])
    dt = float(row["dt"]) if "dt" in one.columns else float(row["tcpa1"]) - events[0].t_cpa
    out = []
    for e, ev in enumerate(events):
        s = str(e + 1)
        tr = tracks[int(resolve_tracks(one, tracks, e + 1)[0])]
        t_audio = np.asarray(spec.t, float)
        t_audio = t_audio[(t_audio >= ev.t_start) & (t_audio <= ev.t_end)]
        f0 = float(row["f0_" + s]) if "f0_" + s in one.columns else ev.f0
        f = model_doppler(tr, float(row["lat"]), float(row["lon"]), float(row["elev"]), t_audio + dt, f0, c)
        out.append((t_audio, f, f"event {s}: {tr.icao}"))
    return out
