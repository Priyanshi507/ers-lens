"""Race-week pipeline: a dated prediction before every race, judged after it, with no one in the loop
except for the FIA's recharge limit, which must be added with its source (configs/rules_2026_races.yaml).

    python scripts/raceweek.py auto                     # what the scheduled workflow runs
    python scripts/raceweek.py predict "Qatar Grand Prix"
    python scripts/raceweek.py judge "Qatar Grand Prix"
    python scripts/raceweek.py scoreboard

Protocol (research log, 2026-11-14 and 2026-11-21): track from the event's qualifying only, original
car, 350 kW, the race's own limit, no lift-and-coast, no altitude; verdict "clip" if the model's
full-throttle drop on the longest straight is 3 km/h or more; dropped if qualifying was wet; judged
right if real race laps clip on half or more of clean laps (clip_share >= 0.5) or, for "no clip",
on less than half. A prediction file is never rewritten.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CLIP_KMH = 3.0
JUDGE_AFTER = timedelta(hours=3)
PRED_DIR = ROOT / "predictions"
CALIBRATION = ROOT / "results" / "calibrated" / "hindcast.csv"
# A season predicts only once its protocol is in the research log; cap_kw None means each race's
# super-clip limit must come from its FIA document (superclip_max_w in the rules file).
SEASONS = {2026: {"car": "configs/car_2026.yaml", "rules": "configs/rules_2026_races.yaml", "cap_kw": 350.0,
                  "protocol": "research log 2026-11-14 and 2026-11-21", "refit": False},
           2027: {"car": "configs/car_2027.yaml", "rules": "configs/rules_2027_races.yaml", "cap_kw": None,
                  "protocol": "research log 2026-12-02, 2027 season protocol", "refit": True}}


def slug(event: str) -> str:
    return event.lower().replace(" grand prix", "").replace(" ", "-")


# Judged by hand before this job existed (log 2026-11-14), so its laps are not under results/raceweek.
MEASURED_BEFORE_JOB = {(2026, "Mexico City Grand Prix"): ROOT / "results" / "oos_real" / "R"}


def per_lap_file(year: int, event: str) -> Path:
    folder = MEASURED_BEFORE_JOB.get((year, event), ROOT / "results" / "raceweek" / str(year) / slug(event) / "real" / "R")
    return folder / f"{year}_{event.lower().replace(' ', '_')}_R_per_lap.csv"


def pred_path(year: int, event: str) -> Path:
    return PRED_DIR / str(year) / f"{slug(event)}.json"


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def write_new(path: Path, record: dict):
    if path.exists():
        raise FileExistsError(f"{path} exists: predictions are never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def add_judgement(path: Path, judgement: dict):
    record = read(path)
    if record is None or record.get("status") != "predicted":
        raise ValueError(f"{path}: no open prediction to judge")
    if "judged_utc" in record:
        raise FileExistsError(f"{path} is already judged")
    record.update(judgement)
    path.write_text(json.dumps(record, indent=2) + "\n")


MIN_LAPS = 20  # as in multi_race.py: below it a race is reported but not used
JUDGEMENT_KEYS = ("judged_utc", "real_clip_share", "real_drop_kmh_median", "real_clean_laps", "right", "inside_80", "inside_adaptive")


def void_judgement(path: Path, reason: str, now: datetime):
    """Moves a judgement, never the prediction, into a dated 'voided' list, so it stays in the record."""
    record = read(path)
    if record is None or "judged_utc" not in record:
        raise ValueError(f"{path}: nothing judged to void")
    old = {k: record.pop(k) for k in JUDGEMENT_KEYS if k in record}
    record.setdefault("voided", []).append({**old, "voided_utc": now.isoformat(timespec="minutes"), "reason": reason})
    path.write_text(json.dumps(record, indent=2) + "\n")


def close_unjudged(path: Path, reason: str, now: datetime):
    """Marks a prediction that will never be judged (e.g. not measurable), so no later run judges it
    with a method changed after its call was known. The prediction itself is not touched."""
    record = read(path)
    if record is None or "judged_utc" in record or "closed" in record:
        raise ValueError(f"{path}: not an open, unjudged prediction")
    record["closed"] = {"closed_utc": now.isoformat(timespec="minutes"), "reason": reason}
    path.write_text(json.dumps(record, indent=2) + "\n")


def verdict(drop_kmh: float) -> str:
    return "clip" if drop_kmh >= CLIP_KMH else "no clip"


def right(call: str, clip_share: float) -> bool:
    return (call == "clip") == (clip_share >= 0.5)


def decide(sessions: list[dict], now: datetime, state) -> tuple[str, str | None]:
    """The single action for this run. sessions: OpenF1 rows with meeting_name, session_name,
    date_start, date_end (UTC). state(event) gives the prediction record or None."""
    by_meeting = {}
    for s in sessions:
        by_meeting.setdefault(s["meeting_name"], {})[s["session_name"]] = s
    done = [(m, v) for m, v in by_meeting.items()
            if "Qualifying" in v and "Race" in v and _t(v["Qualifying"]["date_end"]) <= now]
    if not done:
        return "wait", None
    event, v = max(done, key=lambda mv: _t(mv[1]["Qualifying"]["date_end"]))
    record = state(event)
    race_start, race_end = _t(v["Race"]["date_start"]), _t(v["Race"]["date_end"])
    if record is None:
        return ("predict", event) if now < race_start else ("missed", event)
    if (record.get("status") == "predicted" and "judged_utc" not in record and "closed" not in record
            and now >= race_end + JUDGE_AFTER):
        return "judge", event
    return "wait", event


def _t(text: str) -> datetime:
    return pd.Timestamp(text).tz_convert("UTC").to_pydatetime() if pd.Timestamp(text).tzinfo \
        else pd.Timestamp(text).tz_localize("UTC").to_pydatetime()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(*args: str):
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                   env={**__import__("os").environ, "PYTHONPATH": "src:scripts", "ERSLENS_SOURCE": "openf1"})


def wet_qualifying(year: int, event: str) -> bool:
    from erslens import openf1
    from erslens.ingest import event_info

    key = openf1.session_key(year, event_info(year, event)[1], "Q")
    return any(int(w.get("rainfall") or 0) > 0 for w in openf1.get("weather", ("session_key", key)))


def season(year: int, event: str) -> tuple[str, str, int, str]:
    """Car file, rules file, super-clip cap (kW) and protocol for a race; stops and says what is missing."""
    import yaml

    s = SEASONS.get(year)
    if s is None or s["protocol"] is None:
        raise SystemExit(f"{year}: no race-week protocol registered; register it in the research log, "
                         f"then add it to SEASONS in scripts/raceweek.py")
    rules = (yaml.safe_load((ROOT / s["rules"]).read_text()) or {}).get("events") or {}
    if event not in rules:
        raise SystemExit(f"{event}: add the race recharge limit from the FIA's Power Unit Information "
                         f"document, with its source, to {s['rules']}, then run again")
    cap_kw = s["cap_kw"] if s["cap_kw"] is not None else rules[event].get("superclip_max_w", 0) / 1e3 or None
    if cap_kw is None:
        raise SystemExit(f"{event}: add the super-clip power limit (superclip_max_w) from the FIA's Power Unit "
                         f"Information document, with its source, to {s['rules']}, then run again")
    return s["car"], s["rules"], int(round(cap_kw)), s["protocol"]


def predict(year: int, event: str, now: datetime, race_start: datetime | None = None):
    path = pred_path(year, event)
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    if race_start is not None and now >= race_start:
        raise RuntimeError(f"{event}: the race has started, a prediction now would not be out of sample")
    car_file, rules_file, cap_kw, protocol = season(year, event)
    base = {"event": event, "year": year, "made_utc": now.isoformat(timespec="minutes"), "protocol": protocol}
    if wet_qualifying(year, event):
        write_new(path, {**base, "status": "dropped", "reason": "wet qualifying"})
        return
    out = f"results/raceweek/{year}/{slug(event)}"
    # A folder of its own: results/tracks holds 2026 under the same names, and 2026's Bahrain Grand Prix was held at Sepang.
    tracks = f"{out}/track"
    run("scripts/export_tracks.py", "--year", str(year), "--events", event, "--out", tracks)
    from derate_analysis import bridge_seam
    from erslens.ingest import load_track, save_track

    track_file = ROOT / tracks / f"{event}.npz"
    track, bridged = bridge_seam(load_track(track_file))
    if bridged:
        save_track(track, track_file)
        print(f"{event}: {bridged:.0f} m of off-throttle samples at the line bridged before solving")
    run("scripts/fia_fix.py", "--cars", "original", "--caps", str(cap_kw), "--out", out, "--events", event,
        "--car-config", car_file, "--rules", rules_file, "--tracks", tracks)
    from hindcast_2026 import BRAKES, drop_from_profile

    row = pd.read_csv(ROOT / out / "runs.csv").iloc[-1]
    if str(row.converged) != "True":
        raise RuntimeError(f"{event}: solve did not pass the convergence rule; no prediction written")
    drop = float(drop_from_profile(ROOT / out / "profiles" / f"{event}_original_{cap_kw}.npz", BRAKES))
    write_new(path, {**base, "status": "predicted", "call": verdict(drop), "model_drop_kmh": round(drop, 2),
                     "superclip_mj": round(float(row.superclip_mj), 2), "lap_s": round(float(row.lap_s), 3),
                     "proven_gap_s": round(float(row.optimality_gap_s), 4),
                     "price_s_per_mj": round(float(row.price_s_per_mj), 3),
                     "calibrated": calibrated(drop, year, now),
                     "code_commit": git_commit()})


def calibrated(drop: float, year: int = 2026, now: datetime | None = None) -> dict:
    """Probability of clipping and corrected size; the call stays the registered hard rule. A refit
    season fits on every race measured before now (2027 protocol, research log 2026-12-02)."""
    from erslens.calibrate import adaptive_alpha, forecast, size_range

    hindcast = pd.read_csv(CALIBRATION)
    if not SEASONS[year]["refit"]:
        return {**forecast(*xy(hindcast), drop), "fitted_on": f"{len(hindcast)} hindcast races, research log 2026-12-02"}
    h = measured_before(now)
    alpha = adaptive_alpha([0 if r["inside_adaptive"] else 1 for r in judged(year, now) if "inside_adaptive" in r])
    return {**forecast(*xy(h), drop), "fitted_on": f"{len(h)} races measured before this prediction",
            "frozen": forecast(*xy(hindcast), drop),
            "adaptive_80_kmh": size_range(h.model_drop_kmh, h.observed_drop_kmh, drop, alpha),
            "adaptive_alpha": round(alpha, 4)}


def xy(h: pd.DataFrame):
    return h.model_drop_kmh, h.observed_drop_kmh, (h.clip_share >= 0.5).astype(float)


def judged(year: int | None, before: datetime | None) -> list[dict]:
    """Judged, not closed, predictions (one year, or every year), in the order they were made."""
    files = (PRED_DIR / str(year)).glob("*.json") if year else PRED_DIR.glob("*/*.json")
    files = [f for f in files if f.name != "index.json"]
    rows = [r for r in map(read, files) if r.get("status") == "predicted" and "judged_utc" in r
            and "closed" not in r and (before is None or _t(r["judged_utc"]) < before)]
    return sorted(rows, key=lambda r: _t(r["made_utc"]))


def measured_before(now: datetime | None) -> pd.DataFrame:
    """The hindcast races, then every live race judged before now."""
    live = pd.DataFrame([{"event": f"{r['event']} {r['year']}", "model_drop_kmh": r["model_drop_kmh"],
                          "observed_drop_kmh": r["real_drop_kmh_median"], "clip_share": r["real_clip_share"]}
                         for r in judged(None, now)], columns=["event", "model_drop_kmh", "observed_drop_kmh", "clip_share"])
    hindcast = pd.read_csv(CALIBRATION)
    return pd.concat([hindcast, live], ignore_index=True) if len(live) else hindcast


def judge(year: int, event: str, now: datetime):
    path = pred_path(year, event)
    record = read(path)
    if record is None or record.get("status") != "predicted" or "closed" in record:
        raise SystemExit(f"{event}: no open prediction")
    out = f"results/raceweek/{year}/{slug(event)}/real"
    run("scripts/multi_race.py", "--year", str(year), "--events", event, "--rebase", "--seam-bridge", "--out", out)
    s = pd.read_csv(ROOT / out / "R" / "race_summary.csv").iloc[-1]
    if int(s.clean_laps) < MIN_LAPS:
        # The same floor every other race measure uses; too few laps is a data problem, not a verdict.
        print(f"{event}: only {int(s.clean_laps)} clean laps (< {MIN_LAPS}); not judged, will try again")
        return
    share = float(s.clip_share)
    add_judgement(path, {"judged_utc": now.isoformat(timespec="minutes"), "real_clip_share": round(share, 3),
                         "real_drop_kmh_median": float(s.drop_kmh_median), "real_clean_laps": int(s.clean_laps),
                         "right": right(record["call"], share), **range_check(record, float(s.drop_kmh_median))})


def range_check(record: dict, median: float) -> dict:
    from erslens.calibrate import inside

    c = record.get("calibrated")
    if c is None:
        return {}
    out = {"inside_80": inside(c["size_80_kmh"], median)}
    if "adaptive_80_kmh" in c:
        out["inside_adaptive"] = inside(c["adaptive_80_kmh"], median)
    return out


def scoreboard(year: int) -> pd.DataFrame:
    rows = [read(p) for p in sorted((PRED_DIR / str(year)).glob("*.json")) if p.name != "index.json"]
    rows = [{**r, "status": "closed, not judged"} if "closed" in r else r for r in rows]
    rows = [{**r, "p_clip": r["calibrated"]["p_clip"], "size_80_kmh": r["calibrated"]["size_80_kmh"]}
            if "calibrated" in r else r for r in rows]
    cols = ["event", "made_utc", "status", "call", "model_drop_kmh", "p_clip", "size_80_kmh", "real_clip_share",
            "real_drop_kmh_median", "right", "inside_80", "code_commit"]
    table = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    out = PRED_DIR / str(year) / "scoreboard.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    records = sorted((read(p) for p in (PRED_DIR / str(year)).glob("*.json") if p.name != "index.json"),
                     key=lambda r: _t(r["made_utc"]))
    # Read by the public forecasts page straight from the repository, so it is current without a redeploy.
    index = {"schema": 1, "year": year, "races": records}
    (out.parent / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return table


def openf1_sessions(year: int) -> list[dict]:
    from erslens import openf1

    names = {m["meeting_key"]: m["meeting_name"] for m in openf1.get("meetings", ("year", year))
             if not m.get("is_cancelled")}
    return [{**s, "meeting_name": names[s["meeting_key"]]} for s in openf1.get("sessions", ("year", year))
            if s.get("meeting_key") in names and s.get("session_name") in ("Qualifying", "Race")]


def jolpica_sessions(year: int) -> list[dict]:
    """Qualifying and race times from Jolpica's calendar. End times are generous estimates (qualifying 2 h,
    race 2.5 h), so a prediction waits until qualifying is surely over and a judgement until the race is."""
    from erslens import openf1

    rows = []
    for r in openf1.jolpica(f"{year}.json")["MRData"]["RaceTable"]["Races"]:
        for name, part, hours in (("Qualifying", r.get("Qualifying"), 2.0), ("Race", r, 2.5)):
            if part and part.get("time"):
                start = pd.Timestamp(f"{part['date']}T{part['time']}")
                rows.append({"meeting_name": r["raceName"], "session_name": name,
                             "date_start": start.isoformat(), "date_end": (start + timedelta(hours=hours)).isoformat()})
    return rows


def sessions_for(year: int) -> list[dict]:
    import requests

    try:
        return openf1_sessions(year)
    except requests.HTTPError as e:
        # OpenF1 refuses free requests while a session is live; the calendar is enough to decide.
        if e.response is None or e.response.status_code != 401:
            raise
        print("OpenF1 answered 401 (a session is probably live); using Jolpica's calendar")
        return jolpica_sessions(year)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["auto", "predict", "judge", "void", "close", "scoreboard"])
    ap.add_argument("event", nargs="?")
    ap.add_argument("--year", type=int, default=datetime.now(timezone.utc).year)
    ap.add_argument("--reason", help="why a judgement is voided (stage void)")
    args = ap.parse_args()
    now = datetime.now(timezone.utc)
    if args.stage == "auto":
        sessions = sessions_for(args.year)
        action, event = decide(sessions, now, lambda e: read(pred_path(args.year, e)))
        print(f"{now:%Y-%m-%d %H:%M} UTC: {action} {event or ''}")
        if action == "predict":
            race = next(s for s in sessions if s["meeting_name"] == event and s["session_name"] == "Race")
            predict(args.year, event, now, _t(race["date_start"]))
        elif action == "judge":
            judge(args.year, event, now)
    elif args.stage == "predict":
        predict(args.year, args.event, now)
    elif args.stage == "judge":
        judge(args.year, args.event, now)
    elif args.stage == "void":
        if not args.reason:
            raise SystemExit("void needs --reason")
        void_judgement(pred_path(args.year, args.event), args.reason, now)
    elif args.stage == "close":
        if not args.reason:
            raise SystemExit("close needs --reason")
        close_unjudged(pred_path(args.year, args.event), args.reason, now)
    print(scoreboard(args.year).to_string(index=False))


if __name__ == "__main__":
    main()
