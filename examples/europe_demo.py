"""Europe check on REAL traffic: pick a spot that two real props flew past, synthesise what a
microphone there would have recorded, then let the pipeline find the spot blind.

    python examples/europe_demo.py data/tracks_europe_20260908.parquet out/europe_demo [seed]
"""
import sys
from pathlib import Path

import numpy as np

from dopploc import adsb, pipeline, sim
from dopploc.dem import DEM
from dopploc.geo import REGIONS, haversine

tracks_parquet, out, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
bbox = REGIONS["benelux"]
rng = np.random.default_rng(seed)
dem = DEM()
day0 = adsb.load_tracks(tracks_parquet, bbox=bbox)[0].t[0] // 86400 * 86400
duration = 2400.0

while True:  # random daytime window + spot until exactly two different props pass 0.5-3 km away
    t_rec = day0 + rng.uniform(8, 17) * 3600
    legs = adsb.load_tracks(tracks_parquet, bbox=bbox, t_min=t_rec - 300, t_max=t_rec + duration + 300)
    legs = [t for t in legs if t.category == "prop" and len(t.t) > 20]
    if len(legs) < 2:
        continue
    world = sim.world_from_tracks(legs, seed)
    for _ in range(300):
        tr = legs[rng.integers(len(legs))]
        i = rng.integers(len(tr.t))
        lat = tr.lat[i] + rng.uniform(-0.02, 0.02)
        lon = tr.lon[i] + rng.uniform(-0.03, 0.03)
        elev = float(dem.elevation(lat, lon))
        ev = sim.heard_events(world, lat, lon, elev, t_rec, duration, max_range_m=5000.0)
        ok = len(ev) == 2 and ev[0]["icao"] != ev[1]["icao"] and all(500 < e["range_cpa"] < 3000 for e in ev)
        # the whole pass must be on record: tracks that start or end nearby give half a curve
        ok = ok and all(legs[e["track_index"]].t[0] < e["t_cpa"] - 100 and legs[e["track_index"]].t[-1] > e["t_cpa"] + 100 for e in ev)
        if ok and ev[1]["t_cpa_delayed_audio"] - ev[0]["t_cpa_delayed_audio"] > 300 and all(
            120 < e["t_cpa_delayed_audio"] < duration - 120 for e in ev
        ):
            break
    else:
        continue
    break

print(f"secret spot {lat:.5f}, {lon:.5f} ({elev:.0f} m), recording starts {t_rec:.0f}")
for e in ev:
    print(f"  {e['icao']} {e['type_code']} heard at {e['t_cpa_delayed_audio']:.0f}s, {e['range_cpa']:.0f} m away, {e['v_cpa']:.0f} m/s")
out.mkdir(parents=True, exist_ok=True)
x = sim.synth_recording(world, lat, lon, elev, t_rec, duration, seed=seed, hum_hz=50.0)
sim.write_wav(out / "audio.wav", x, 2000)

best, _, _ = pipeline.locate(out / "audio.wav", tracks_parquet, bbox, out, dem=dem)
top = best.iloc[0]
print(f"error: {haversine(top.lat, top.lon, lat, lon):.0f} m, start time error {top['dt'] - t_rec:+.1f} s")
