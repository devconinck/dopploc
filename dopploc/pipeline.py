"""End-to-end: audio + ADS-B tracks -> ranked recording locations.

    python -m dopploc.pipeline locate AUDIO --tracks T.parquet --bbox LAT0 LON0 LAT1 LON1 --out DIR
        [--event T0 T1 F_LO F_HI]...   measure events from hand-picked spectrogram boxes
        [--pick I J]                   or pick auto-detected events by index
        [--d-range MIN MAX]            override the fitted CPA distance range
        [--t-start UNIX --t-tol S]     known recording start (required for a single event)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import adsb, audio, score, search
from .dem import DEM, ConstantDEM
from .geo import REGIONS, parse_time
from .types import SPEED_OF_SOUND, EventMeasurement


def _ev_dict(ev: EventMeasurement) -> dict:
    keys = ("t_cpa", "f0", "v", "v_min", "v_max", "d", "d_min", "d_max", "t_start", "t_end", "t_cpa_tol", "f0_tol_frac")
    return {k: round(float(getattr(ev, k)), 3) for k in keys}


def locate(
    audio_path,
    tracks_parquet,
    bbox,
    out_dir,
    *,
    boxes=(),
    pick=None,
    t_start=None,
    t_tol=None,
    d_range=None,
    dem=None,
    quiet=True,
    silence_radius_m=1500.0,
    offset_tol=None,
    metric="brightness",
    top_pairs=30,
    max_candidates=400_000,
    c=SPEED_OF_SOUND,
    log=print,
):
    """Run the whole method. Returns (best DataFrame, events, heatmaps)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tic = time.time()

    x, sr = audio.load_audio(audio_path)
    spec = audio.compute_spectrogram(x, sr)
    if boxes:
        events = [audio.measure_event(spec, *b, c=c) for b in boxes]
    else:
        detected = audio.detect_events(spec, c=c)
        log(f"auto-detected {len(detected)} events: " + ", ".join(f"[{i}] t={e.t_cpa:.0f}s f0={e.f0:.1f}" for i, e in enumerate(detected)))
        events = [detected[i] for i in pick] if pick else detected[:2]
    events = sorted(events, key=lambda e: e.t_cpa)
    if not 1 <= len(events) <= 2:
        raise SystemExit("need one or two events")
    if len(events) == 1 and t_start is None:
        raise SystemExit("a single event needs --t-start (known recording time)")
    for i, ev in enumerate(events):
        if d_range:  # the ideal-curve fit constrains distance weakly on faint/partial curves
            ev.d_min, ev.d_max = d_range
        log(f"event {i + 1}: {_ev_dict(ev)}")
    (out / "events.json").write_text(json.dumps([_ev_dict(e) for e in events], indent=1))

    # The gap between the two flyovers is known-quiet: nothing else may pass close by in it.
    quiet_intervals = []
    if quiet and len(events) == 2 and events[1].t_start > events[0].t_end:
        quiet_intervals = [(events[0].t_end, events[1].t_start)]

    lat0, lon0, lat1, lon1 = bbox
    pad = 0.15  # tracks just outside the search box are still audible inside it
    t_min = t_max = None
    if t_start is not None:
        t_min, t_max = t_start - (t_tol or 0) - 600, t_start + (t_tol or 0) + spec.t[-1] + 600
    tracks = adsb.load_tracks(tracks_parquet, bbox=(lat0 - pad, lon0 - pad, lat1 + pad, lon1 + pad), t_min=t_min, t_max=t_max)
    tracks = [t for t in tracks if t.category != "jet"]
    log(f"{len(tracks)} non-jet track legs loaded ({time.time() - tic:.0f}s)")

    dem = dem or DEM()
    cands = search.find_candidates(
        tracks, events, dem, bbox, t_rec_start=t_start, t_rec_tol=t_tol, offset_tol=offset_tol,
        quiet_intervals=quiet_intervals, silence_radius_m=silence_radius_m, c=c, progress=True,
    )
    pair_cols = ["icao1", "icao2"] if len(events) == 2 else ["icao1"]
    log(f"stage 1: {len(cands)} candidate points, {cands.groupby(pair_cols).ngroups if len(cands) else 0} flight combinations ({time.time() - tic:.0f}s)")
    if not len(cands):
        raise SystemExit("no candidates survive the filters")
    if len(cands) > max_candidates:
        # Keep every flight combination but thin each one's points evenly; refine() re-grids at 100 m anyway.
        keep = int(np.ceil(len(cands) / max_candidates))
        cands = cands[cands.groupby(pair_cols).cumcount() % keep == 0].reset_index(drop=True)
        log(f"thinned to {len(cands)} for scoring")

    kw = dict(metric=metric, c=c, t_rec_start=t_start, t_rec_tol=t_tol)
    scored = score.score_candidates(cands, tracks, spec, events, progress=True, **kw)
    best, heat = score.refine(scored, tracks, spec, events, dem, top_pairs=top_pairs, progress=True, **kw)
    best = best.reset_index(drop=True)
    best["t_rec_start_utc"] = pd.to_datetime(best["dt"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    best.to_csv(out / "results.csv", index=False)
    log(f"stage 2 done ({time.time() - tic:.0f}s). Top results:")
    cols = ["lat", "lon", *pair_cols, "score", "t_rec_start_utc"]
    log(best[cols].head(8).to_string())

    for rank in range(min(3, len(best))):
        row = best.iloc[rank]
        curves = score.modelled_curves(row, tracks, spec, events, c=c)
        for k, ev in enumerate(events):
            audio.plot_spectrogram(
                spec, curves=curves, path=out / f"rank{rank + 1}_event{k + 1}.png",
                t_range=(ev.t_start - 30, ev.t_end + 30), f_range=(ev.f0 * 0.6, ev.f0 * 1.5),
            )
    write_map(out / "map.html", best, heat, tracks, events)
    log(f"wrote {out / 'map.html'}")
    return best, events, heat


def write_map(path, best, heat, tracks, events, top=10) -> None:
    """Self-contained Leaflet map: ranked points, the winner's score heat-map and its two flight paths."""
    top_rows = best.head(top)
    win = top_rows.iloc[0]
    key = tuple(win[k] for k in (["icao1", "icao2"] if "icao2" in win else ["icao1"]))
    h = heat.get(key)
    hm = [] if h is None else h.nlargest(1500, "score")[["lat", "lon", "score"]].round(6).values.tolist()
    paths = []
    for k in range(len(events)):
        tr = tracks[int(win[f"trk{k + 1}"])]
        sel = np.abs(tr.t - win[f"tcpa{k + 1}"]) < 240
        paths.append({"icao": tr.icao, "type": tr.type_code, "pts": np.c_[tr.lat[sel], tr.lon[sel]].round(5).tolist()})
    pts = [
        {"rank": i + 1, "lat": float(r.lat), "lon": float(r.lon), "score": round(float(r.score), 2),
         "flights": " / ".join(str(r[f"icao{k + 1}"]) for k in range(len(events))), "start": r.t_rec_start_utc}
        for i, r in top_rows.iterrows()
    ]
    html = """<!doctype html><meta charset=utf-8><title>dopploc result</title>
<link rel=stylesheet href=https://unpkg.com/leaflet@1.9.4/dist/leaflet.css>
<script src=https://unpkg.com/leaflet@1.9.4/dist/leaflet.js></script>
<style>html,body,#m{height:100%;margin:0}</style><div id=m></div><script>
const D=__DATA__;const m=L.map('m').setView([D.pts[0].lat,D.pts[0].lon],14);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{attribution:'Esri'}).addTo(m);
const s=D.heat.map(h=>h[2]),lo=Math.min(...s),hi=Math.max(...s);
D.heat.forEach(h=>{const q=(h[2]-lo)/(hi-lo||1);L.circleMarker([h[0],h[1]],{radius:4,stroke:false,fillOpacity:.15+.6*q,fillColor:`hsl(${60-60*q},100%,50%)`}).addTo(m)});
D.paths.forEach((p,i)=>L.polyline(p.pts,{color:i?'#ff4fd8':'#3dff7a',weight:2}).bindTooltip(`flight ${i+1}: ${p.icao} ${p.type||''}`).addTo(m));
D.pts.forEach(p=>L.marker([p.lat,p.lon],{opacity:p.rank==1?1:.55}).bindPopup(`#${p.rank} score ${p.score}<br>${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}<br>flights ${p.flights}<br>recording start ${p.start} UTC`).addTo(m));
</script>"""
    Path(path).write_text(html.replace("__DATA__", json.dumps({"pts": pts, "heat": hm, "paths": paths})), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="dopploc.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("locate")
    a.add_argument("audio")
    a.add_argument("--tracks", required=True)
    a.add_argument("--region", choices=sorted(REGIONS), help="named search area instead of --bbox")
    a.add_argument("--bbox", nargs=4, type=float, metavar=("LAT0", "LON0", "LAT1", "LON1"))
    a.add_argument("--out", required=True)
    a.add_argument("--event", nargs=4, type=float, action="append", default=[], metavar=("T0", "T1", "F_LO", "F_HI"))
    a.add_argument("--pick", nargs="+", type=int)
    a.add_argument("--t-start", type=parse_time, help="recording start: unix seconds or ISO-8601 (UTC unless an offset is given)")
    a.add_argument("--t-tol", type=float)
    a.add_argument("--d-range", nargs=2, type=float, metavar=("MIN", "MAX"), help="override the fitted CPA slant-distance range (m)")
    a.add_argument("--flat", type=float, help="use a constant terrain elevation (m) instead of SRTM")
    a.add_argument("--no-quiet", action="store_true", help="do not apply the silence filter")
    a.add_argument("--silence-radius", type=float, default=1500.0)
    a.add_argument("--offset-tol", type=float)
    a.add_argument("--metric", choices=["brightness", "ridge"], default="brightness")
    a.add_argument("--top-pairs", type=int, default=30)
    ns = p.parse_args(argv)
    if not (ns.bbox or ns.region):
        p.error("give --bbox or --region")
    locate(
        ns.audio, ns.tracks, tuple(ns.bbox or REGIONS[ns.region]), ns.out, boxes=ns.event, pick=ns.pick, t_start=ns.t_start, t_tol=ns.t_tol, d_range=ns.d_range,
        dem=None if ns.flat is None else ConstantDEM(ns.flat), quiet=not ns.no_quiet,
        silence_radius_m=ns.silence_radius, offset_tol=ns.offset_tol, metric=ns.metric, top_pairs=ns.top_pairs,
    )


if __name__ == "__main__":
    main()
