# dopploc

Locates where an audio recording was made from the Doppler curves of propeller aircraft
flying past, matched against public ADS-B flight tracks. A reconstruction of the method
described in colsto's video "I discovered a sound that leaks your exact location".

## How it works

1. **Audio** (`audio.py`): 4-second-window spectrogram of 40-400 Hz; flyover curves are traced
   and fitted with an ideal straight-line Doppler curve, giving a rough speed range,
   closest-approach (CPA) distance range and heard-CPA time per event.
2. **Flight data** (`adsb.py`, `dem.py`): one day of adsb.lol `globe_history` traces, jets removed
   via ICAO Doc 8643 type codes; SRTM terrain so slant ranges use height above ground.
3. **Coarse search** (`search.py`): on a 200 m lattice, keep points that heard a flight of the right
   speed at the right slant distance, then another one the measured number of seconds later
   (using sound-delayed CPA times), and nothing else close by in between.
4. **Fine scoring** (`physics.py`, `score.py`): for each survivor, model the exact curve it would
   have heard from the real flight geometry (radial velocity at emission time), overlay it on the
   spectrogram and sum brightness. Event 1 absorbs the measurement error in time; event 2 is
   locked to it by flight geometry. Survivors are refined to 100 m, then 25 m.

Modelled curves (thin lines) from real flight tracks over the spectrogram of a real recording,
at the location the search found:

![event 1](docs/real_event1.png)
![event 2](docs/real_event2.png)

`sim.py` generates synthetic worlds (traffic + the audio heard at a hidden spot) for testing.

## Usage

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
# ffmpeg must be on PATH

python -m dopploc.adsb download --date 2026-09-08 --dest data/raw
python -m dopploc.adsb extract --parts data/raw/*.tar.a* --out data/tracks.parquet --bbox 40.2 -74.6 41.5 -72.6

python -m dopploc.audio recording.webm --out out/events          # list detected events + PNGs
python -m dopploc.pipeline locate recording.webm --tracks data/tracks.parquet \
    --bbox 40.2 -74.6 41.5 -72.6 --pick 4 6 --out out/result      # two events, time unknown
```

Outputs: `results.csv` (best point per flight pair), `map.html`, and `rankN_eventM.png`
(modelled curve over the spectrogram). A single event needs `--t-start UNIX --t-tol S`.
`--event T0 T1 F_LO F_HI` measures a hand-picked spectrogram box instead of auto-detection.

Tests: `python -m pytest` (network tests: `-m network`).

## Europe

Flight data (adsb.lol) and terrain (SRTM) are global, so only the search area changes:

```bash
python -m dopploc.adsb download --date 2026-11-23 --dest data/raw      # the day's archive appears a day or two later
python -m dopploc.adsb extract --parts data/raw/*.tar.a* --out data/tracks_eu.parquet --region europe
python -m dopploc.audio myrecording.m4a --out out/events               # look at the PNGs, note the event numbers
python -m dopploc.pipeline locate myrecording.m4a --tracks data/tracks_eu.parquet --region benelux     --pick 0 1 --t-start 2026-11-23T14:05:00+01:00 --t-tol 120 --out out/result
```

Regions: `europe`, `benelux`, `conus`, or any `--bbox`. Keep the search area country-sized: terrain
tiles are downloaded for every 1-degree square that contains candidates. `--t-start` is optional
with two flyovers but makes the search much faster and more reliable.

`examples/europe_demo.py` checks the path on real Benelux traffic with synthesised audio.

## Limits

- Constant sound speed, no wind, no terrain shadowing.
- Aircraft without ADS-B (or with only noisy MLAT/TIS-B positions) cannot be matched.
- The ideal-curve fit constrains CPA distance weakly on faint or partial curves; use `--d-range`.
- Far fewer light aircraft carry ADS-B in Europe than in the US (about 3,700 propeller aircraft seen
  over Europe on the test day against 20,000 over the US); a plane without it can never be matched.
- Slow, faint or half-visible curves are often mis-measured by the auto-detector; check the event
  PNGs and use `--event` boxes if a fit looks wrong.
- A single distant flyover identifies the aircraft but leaves kilometres of ambiguity in position.
