"""End-to-end: simulate a world, record audio at a secret spot, and let the pipeline find it blind."""
from dopploc import pipeline, sim
from dopploc.dem import ConstantDEM
from dopploc.geo import haversine


def test_locates_simulated_recording(tmp_path):
    sc = sim.make_scenario(1)
    sim.save_scenario(tmp_path / "sc", sc)
    obs = sc["observer"]

    best, events, _ = pipeline.locate(
        tmp_path / "sc" / "audio.wav", tmp_path / "sc" / "tracks.parquet", tuple(sc["bbox"]), tmp_path / "out",
        dem=ConstantDEM(obs["elev"]), log=lambda *_: None,
    )

    top = best.iloc[0]
    assert len(events) == 2
    assert (top.icao1, top.icao2) == tuple(e["icao"] for e in sc["events"])
    assert haversine(top.lat, top.lon, obs["lat"], obs["lon"]) < 100
    assert abs(top["dt"] - sc["t_rec_start"]) < 2
    assert (tmp_path / "out" / "map.html").exists()
