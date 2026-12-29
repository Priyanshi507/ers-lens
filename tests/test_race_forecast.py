import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

import race_forecast as rf
import raceweek as rw
from erslens.ingest import load_track
from erslens.params import load_car_params

TRACKS = Path("results/tracks")


def test_each_race_is_solved_on_the_track_built_for_it(tmp_path, monkeypatch):
    """2026's Bahrain Grand Prix was held at Sepang, and its track file has the name of 2027's opening race."""
    calls = []
    monkeypatch.setattr(rw, "ROOT", tmp_path)
    monkeypatch.setattr(rw, "season", lambda y, e: ("car.yaml", "rules.yaml", 375, "test"))
    monkeypatch.setattr(rw, "wet_qualifying", lambda y, e: False)
    monkeypatch.setattr(rw, "pred_path", lambda y, e: tmp_path / "p.json")

    def record(*args):
        calls.append(args)
        if "scripts/fia_fix.py" in args:
            raise SystemExit("solver reached")
        folder = tmp_path / args[args.index("--out") + 1]
        folder.mkdir(parents=True)
        (folder / "Bahrain Grand Prix.npz").write_bytes((TRACKS / "Qatar Grand Prix.npz").resolve().read_bytes())

    monkeypatch.setattr(rw, "run", record)
    with pytest.raises(SystemExit, match="solver reached"):
        rw.predict(2027, "Bahrain Grand Prix", datetime(2027, 3, 13, 20, tzinfo=timezone.utc))
    export, solve = calls
    folder = export[export.index("--out") + 1]
    assert folder == solve[solve.index("--tracks") + 1] == "results/raceweek/2027/bahrain/track"


def test_a_circuit_is_known_by_its_shape_and_not_by_its_name():
    sepang, qatar = (load_track(TRACKS / f"{n} Grand Prix.npz") for n in ("Bahrain", "Qatar"))
    assert rf.corner_ratio("Bahrain Grand Prix", sepang) == (0.923, "measured there in 2026")
    assert rf.corner_ratio("Bahrain Grand Prix", qatar)[1] == "median of the 2026 circuits"
    names = [p.stem for p in TRACKS.glob("*.npz")]
    tracks = [load_track(TRACKS / f"{n}.npz") for n in names]
    assert max(rf.likeness(a, b) for i, a in enumerate(tracks) for b in tracks[:i]) < 0.5 < rf.SAME_CIRCUIT


def test_the_inputs_are_those_of_the_judged_model():
    old, new = (json.loads(Path(f"configs/race_inputs_{y}.json").read_text()) for y in (2026, 2027))
    assert new["push_n"] == old["push_n"] and all(new["circuits"][k] == v for k, v in old["circuits"].items())


def test_2026_setup_is_the_judged_one():
    import race_inputs as ri

    track, car = ri.setup("Abu Dhabi Grand Prix", "race")
    from erslens.strategy import race_rules

    base = race_rules(load_car_params("configs/car_2026.yaml"), "Abu Dhabi Grand Prix").with_(superclip_max_w=350e3)
    plain = load_track(TRACKS / "Abu Dhabi Grand Prix.npz")
    t, c = rf.race_setup(plain, base, rf.corner_ratio("Abu Dhabi Grand Prix", plain)[0], "race", 100.0)
    assert c == car and np.allclose(t.v_limit_ms, track.v_limit_ms, equal_nan=True)


def pair(first, second, real, share):
    return ({"model_drop_kmh": first, "real_drop_kmh_median": real, "real_clip_share": share, "right": (first >= 3) == (share >= 0.5)},
            {"race": {"model_drop_kmh": second}})


def test_marks():
    good = [pair(30.0, 12.0, 10.0, 0.9)] * 9 + [pair(8.0, 1.0, 0.0, 0.1)]
    s = rf.verdicts(good)
    assert s["RS1_held"] and s["RS2_held"] and s["RS3_held"] and s["calls_second"] == 10 and s["size_ratio"] == 1.2
    unsolved = rf.verdicts(good[:-1] + [(good[-1][0], {"race": {"model_drop_kmh": None}})])
    assert unsolved["solved"] == 9 and unsolved["calls_second"] == 9
    assert "RS1_held" not in rf.verdicts(good[:9])


def test_the_second_forecast_leaves_the_first_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "PRED_DIR", tmp_path)
    (tmp_path / "2027/race_inputs").mkdir(parents=True)
    rw.write_new(rw.pred_path(2027, "A Grand Prix"), {"event": "A Grand Prix", "status": "predicted", "made_utc": "2027-03-13T18:00+00:00"})
    rw.write_new(rf.path_for(2027, "A Grand Prix"), {"event": "A Grand Prix", "status": "predicted"})
    assert len(rw.scoreboard(2027)) == 1
    assert "power_fall_kw_per_s" in yaml.safe_load(Path("configs/rules_2027_races.yaml").read_text())


def test_a_level_lap_is_tried_from_every_start_before_spare_charge_is_accepted(tmp_path, monkeypatch):
    """The first rehearsal took spare charge at once, and gave 6.1 km/h where the judged lap has 5.9."""
    from erslens import power_fall

    tried = []
    monkeypatch.setattr(power_fall, "solve_converged", lambda *a, spare_gap_s: tried.append(spare_gap_s) or (None, None))
    monkeypatch.setattr(power_fall, "lap_ok", lambda *a: False)
    car = load_car_params("configs/car_2027.yaml")
    assert rf.solve(None, car, tmp_path / "x.npz") == {"model_drop_kmh": None}
    n = len(power_fall.STARTS)
    assert tried == [0.0] * n + [power_fall.SPARE_GAP_S] * n


def test_the_second_forecast_is_written_only_before_the_race(tmp_path, monkeypatch):
    event = "Bahrain Grand Prix"
    for module in (rf, rw):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(rw, "PRED_DIR", tmp_path / "predictions")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/car_2027.yaml").write_text(Path("configs/car_2027.yaml").read_text())
    (tmp_path / "configs/rules_2027_races.yaml").write_text(yaml.safe_dump(
        {"events": {event: {"harvest_per_lap_j": 8.0e6, "superclip_max_w": 375000}}, "power_fall_kw_per_s": {event: 50}}))
    folder = tmp_path / "results/raceweek/2027/bahrain/track"
    folder.mkdir(parents=True)
    (folder / f"{event}.npz").write_bytes((TRACKS / "Qatar Grand Prix.npz").read_bytes())
    seen = []
    monkeypatch.setattr(rf, "solve", lambda track, car, profile: seen.append(car) or {"model_drop_kmh": 7.0 if car.engine_charges_in_corners else 9.0})
    soon, past = datetime(2999, 1, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc)
    past = min(past, datetime.now(timezone.utc))

    rf.predict(2027, event, soon)
    assert not seen and not rf.path_for(2027, event).exists()   # no registered forecast yet
    rw.write_new(rw.pred_path(2027, event), {"event": event, "status": "predicted"})
    with pytest.raises(RuntimeError, match="after the race had started"):
        rf.predict(2027, event, past)
    assert not rf.path_for(2027, event).exists()
    rf.predict(2027, event, soon)
    record = json.loads(rf.path_for(2027, event).read_text())
    assert record["call"] == "clip" and record["race"]["model_drop_kmh"] == 7.0 and record["push"]["model_drop_kmh"] == 9.0
    assert (record["power_fall_kw_per_s"], record["power_fall_source"]) == (50, "FIA document")
    assert record["corner_ratio"] == 0.922 and record["corner_ratio_source"] == "median of the 2026 circuits"
    assert seen[-2].power_fall_w_per_s == 50e3 and seen[-2].harvest_per_lap_j == 8.0e6
    n = len(seen)
    rf.predict(2027, event, soon)
    assert len(seen) == n   # never made twice
