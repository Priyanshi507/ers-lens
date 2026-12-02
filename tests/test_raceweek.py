import json
import sys
from datetime import datetime, timezone

import pytest

sys.path.insert(0, "scripts")
import raceweek  # noqa: E402
from raceweek import add_judgement, decide, right, verdict, write_new  # noqa: E402


def session(meeting, name, start, end):
    return {"meeting_name": meeting, "session_name": name, "date_start": start, "date_end": end}


WEEK = [session("Qatar Grand Prix", "Qualifying", "2026-11-28T18:00:00+00:00", "2026-11-28T19:00:00+00:00"),
        session("Qatar Grand Prix", "Race", "2026-11-29T16:00:00+00:00", "2026-11-29T18:00:00+00:00"),
        session("Las Vegas Grand Prix", "Qualifying", "2026-11-21T04:00:00+00:00", "2026-11-21T05:00:00+00:00"),
        session("Las Vegas Grand Prix", "Race", "2026-11-22T04:00:00+00:00", "2026-11-22T06:00:00+00:00")]


def at(text):
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def test_predicts_between_qualifying_and_the_race():
    assert decide(WEEK, at("2026-11-28T20:00:00+00:00"), lambda e: None) == ("predict", "Qatar Grand Prix")


def test_never_predicts_once_the_race_has_started():
    assert decide(WEEK, at("2026-11-29T16:30:00+00:00"), lambda e: None) == ("missed", "Qatar Grand Prix")


def test_judges_three_hours_after_the_race():
    state = lambda e: {"status": "predicted"}
    assert decide(WEEK, at("2026-11-29T20:00:00+00:00"), state) == ("wait", "Qatar Grand Prix")
    assert decide(WEEK, at("2026-11-29T21:00:00+00:00"), state) == ("judge", "Qatar Grand Prix")


def test_does_nothing_when_judged_or_dropped():
    assert decide(WEEK, at("2026-12-01T00:00:00+00:00"), lambda e: {"status": "predicted", "judged_utc": "x"})[0] == "wait"
    assert decide(WEEK, at("2026-12-01T00:00:00+00:00"), lambda e: {"status": "dropped"})[0] == "wait"


def test_waits_before_any_qualifying():
    assert decide(WEEK, at("2026-11-20T00:00:00+00:00"), lambda e: None) == ("wait", None)


def test_verdict_and_judgement_rules():
    assert verdict(3.0) == "clip" and verdict(2.99) == "no clip"
    assert right("clip", 0.5) and not right("clip", 0.49)
    assert right("no clip", 0.18) and not right("no clip", 0.6)


def test_a_prediction_file_is_never_rewritten(tmp_path):
    p = tmp_path / "x.json"
    write_new(p, {"status": "predicted", "call": "clip"})
    with pytest.raises(FileExistsError):
        write_new(p, {"status": "predicted", "call": "no clip"})
    add_judgement(p, {"judged_utc": "t", "right": True})
    with pytest.raises(FileExistsError):
        add_judgement(p, {"judged_utc": "t2", "right": False})
    assert json.loads(p.read_text())["call"] == "clip"


def test_scoreboard_reads_the_committed_predictions():
    table = raceweek.scoreboard(2026)
    mexico = table[table.event == "Mexico City Grand Prix"].iloc[0]
    assert mexico.call == "no clip" and bool(mexico.right)
    assert "Las Vegas Grand Prix" in set(table.event)
    index = json.loads((raceweek.PRED_DIR / "2026" / "index.json").read_text())
    files = {p.stem for p in (raceweek.PRED_DIR / "2026").glob("*.json")} - {"index"}
    assert index["schema"] == 1 and len(index["races"]) == len(files) == len(table)
    assert [r["made_utc"] for r in index["races"]] == sorted(r["made_utc"] for r in index["races"])


def test_jolpica_calendar_stands_in_when_openf1_refuses(monkeypatch):
    import requests

    schedule = {"MRData": {"RaceTable": {"Races": [
        {"raceName": "Qatar Grand Prix", "date": "2026-11-29", "time": "16:00:00Z",
         "Qualifying": {"date": "2026-11-28", "time": "18:00:00Z"}}]}}}
    from erslens import openf1

    refused = requests.Response()
    refused.status_code = 401

    def no(year):
        raise requests.HTTPError(response=refused)

    monkeypatch.setattr(raceweek, "openf1_sessions", no)
    monkeypatch.setattr(openf1, "jolpica", lambda path, cache_dir=None: schedule)
    rows = raceweek.sessions_for(2026)
    none = lambda e: None
    assert decide(rows, at("2026-11-28T19:30:00+00:00"), none) == ("wait", None)
    assert decide(rows, at("2026-11-28T20:30:00+00:00"), none) == ("predict", "Qatar Grand Prix")
    record = lambda e: {"status": "predicted"}
    assert decide(rows, at("2026-11-29T21:00:00+00:00"), record) == ("wait", "Qatar Grand Prix")
    assert decide(rows, at("2026-11-29T21:31:00+00:00"), record) == ("judge", "Qatar Grand Prix")


def test_other_openf1_errors_still_fail(monkeypatch):
    import requests

    broken = requests.Response()
    broken.status_code = 500

    def no(year):
        raise requests.HTTPError(response=broken)

    monkeypatch.setattr(raceweek, "openf1_sessions", no)
    with pytest.raises(requests.HTTPError):
        raceweek.sessions_for(2026)


def test_too_few_clean_laps_is_not_a_judgement(tmp_path, monkeypatch):
    path = tmp_path / "x.json"
    write_new(path, {"event": "X", "status": "predicted", "call": "clip"})
    monkeypatch.setattr(raceweek, "pred_path", lambda y, e: path)
    monkeypatch.setattr(raceweek, "ROOT", tmp_path)

    def fake_run(*args):
        out = tmp_path / args[args.index("--out") + 1] / "R"
        out.mkdir(parents=True, exist_ok=True)
        out.joinpath("race_summary.csv").write_text("event,clean_laps,clip_share,drop_kmh_median\nX,2,0.0,1.0\n")

    monkeypatch.setattr(raceweek, "run", fake_run)
    raceweek.judge(2026, "X", at("2026-11-30T00:00:00+00:00"))
    assert "judged_utc" not in json.loads(path.read_text())
    assert raceweek.MIN_LAPS == 20


def test_a_voided_judgement_stays_in_the_record(tmp_path):
    path = tmp_path / "x.json"
    write_new(path, {"event": "X", "status": "predicted", "call": "clip", "model_drop_kmh": 19.9})
    add_judgement(path, {"judged_utc": "2026-11-30T00:29+00:00", "real_clip_share": 0.0,
                         "real_drop_kmh_median": 1.0, "real_clean_laps": 2, "right": False})
    raceweek.void_judgement(path, "2 clean laps", at("2026-11-30T08:00:00+00:00"))
    r = json.loads(path.read_text())
    assert "judged_utc" not in r and r["model_drop_kmh"] == 19.9 and r["call"] == "clip"
    assert r["voided"][0]["real_clean_laps"] == 2 and r["voided"][0]["reason"] == "2 clean laps"
    assert decide([{"meeting_name": "X", "session_name": "Qualifying", "date_start": "2026-11-28T18:00:00+00:00",
                    "date_end": "2026-11-28T19:00:00+00:00"},
                   {"meeting_name": "X", "session_name": "Race", "date_start": "2026-11-29T16:00:00+00:00",
                    "date_end": "2026-11-29T18:00:00+00:00"}], at("2026-11-30T09:00:00+00:00"),
                  lambda e: r) == ("judge", "X")
    add_judgement(path, {"judged_utc": "2026-11-30T09:00+00:00", "right": True})
    assert len(json.loads(path.read_text())["voided"]) == 1


def test_a_closed_prediction_is_never_judged(tmp_path):
    path = tmp_path / "x.json"
    write_new(path, {"event": "X", "status": "predicted", "call": "clip"})
    raceweek.close_unjudged(path, "not measurable", at("2026-11-30T08:00:00+00:00"))
    r = json.loads(path.read_text())
    assert r["closed"]["reason"] == "not measurable" and r["call"] == "clip"
    sessions = [{"meeting_name": "X", "session_name": "Qualifying", "date_start": "2026-11-28T18:00:00+00:00",
                 "date_end": "2026-11-28T19:00:00+00:00"},
                {"meeting_name": "X", "session_name": "Race", "date_start": "2026-11-29T16:00:00+00:00",
                 "date_end": "2026-11-29T18:00:00+00:00"}]
    assert decide(sessions, at("2026-11-30T09:00:00+00:00"), lambda e: r) == ("wait", "X")
    with pytest.raises(ValueError):
        raceweek.close_unjudged(path, "again", at("2026-11-30T09:00:00+00:00"))


def test_a_season_predicts_only_with_its_protocol_and_limits(tmp_path, monkeypatch):
    assert raceweek.season(2026, "Las Vegas Grand Prix") == (
        "configs/car_2026.yaml", "configs/rules_2026_races.yaml", 350, "research log 2026-11-14 and 2026-11-21")
    with pytest.raises(SystemExit, match="recharge limit"):
        raceweek.season(2026, "Nowhere Grand Prix")
    with pytest.raises(SystemExit, match="no race-week protocol"):
        raceweek.season(2028, "Australian Grand Prix")
    with pytest.raises(SystemExit, match="rules_2027_races.yaml"):
        raceweek.season(2027, "Australian Grand Prix")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "r.yaml").write_text(
        "events:\n  A Grand Prix:\n    harvest_per_lap_j: 8.0e6\n  B Grand Prix:\n"
        "    harvest_per_lap_j: 8.0e6\n    superclip_max_w: 375000.0\n")
    monkeypatch.setattr(raceweek, "ROOT", tmp_path)
    monkeypatch.setitem(raceweek.SEASONS, 2027, {"car": "configs/car_2027.yaml", "rules": "configs/r.yaml",
                                                 "cap_kw": None, "protocol": "test", "refit": True})
    with pytest.raises(SystemExit, match="super-clip power limit"):
        raceweek.season(2027, "A Grand Prix")
    assert raceweek.season(2027, "B Grand Prix")[2:] == (375, "test")
