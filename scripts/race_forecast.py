"""A second forecast for every 2027 race: the same question with a race's corner speeds (research log, 2026-12-29).

It stands beside the registered forecast of scripts/raceweek.py, never replaces it, and is judged on its own marks RS1-RS3.

    python scripts/race_forecast.py auto       # after raceweek.py auto, in the same workflow
    python scripts/race_forecast.py verdict    # once, after the last 2027 race
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import raceweek as rw  # noqa: E402

INPUTS = ROOT / "configs/race_inputs_2027.json"
ARMS = ("race", "push")          # with and without charging in corners; "race" is judged
SAME_CIRCUIT = 0.8               # correlation of the two corner-speed profiles
DEFAULT_FALL_KW_PER_S = 100.0
GIVE_UP_S = 100 * 60


def path_for(year: int, event: str) -> Path:
    return rw.PRED_DIR / str(year) / "race_inputs" / f"{rw.slug(event)}.json"


def likeness(a, b) -> float:
    x = np.linspace(0, 1, 500)
    p, q = (np.interp(x, t.distance_m / t.length_m, np.minimum(t.v_limit_ms, 95.0)) for t in (a, b))
    return float(np.corrcoef(p, q)[0, 1])


def corner_ratio(event: str, track) -> tuple[float, str]:
    """Race over qualifying corner speed measured there in 2026, or the median circuit's if the race was not run there."""
    from erslens.ingest import load_track
    from hindcast_2026 import NAMES

    measured = json.loads(INPUTS.read_text())["circuits"]
    name = NAMES.get(event, event)
    old = ROOT / "results/tracks" / f"{name}.npz"
    if name in measured and old.exists() and likeness(track, load_track(old)) >= SAME_CIRCUIT:
        return measured[name]["corner_ratio"], "measured there in 2026"
    return round(float(np.median([c["corner_ratio"] for c in measured.values()])), 3), "median of the 2026 circuits"


def race_setup(track, car, ratio: float, arm: str, fall_kw_per_s: float):
    from erslens.params import electrical_limits

    car = car.with_(brake_g_low=car.brake_g_low * ratio**2, brake_g_high=car.brake_g_high * ratio**2,
                    traction_max_n=json.loads(INPUTS.read_text())["push_n"], engine_charges_in_corners=arm == "race")
    return (replace(track, v_limit_ms=track.v_limit_ms * ratio),
            electrical_limits(car).with_(power_fall_w_per_s=fall_kw_per_s * 1e3))


def solve(track, car, profile: Path) -> dict:
    """The search of power_fall.solve_restarting, spare charge at the end only as a last resort, with a limit on time."""
    from erslens.power_fall import SPARE_GAP_S, STARTS, lap_ok, solve_converged
    from hindcast_2026 import drop_from_profile

    began = time.monotonic()
    for gap, until in ((0.0, GIVE_UP_S / 2), (SPARE_GAP_S, GIVE_UP_S)):
        for start in STARTS:
            if time.monotonic() - began > until:
                break
            sol, coarser = solve_converged(track, car, 0.5 * car.es_capacity_j, *start, spare_gap_s=gap)
            if lap_ok(sol, coarser):
                t = sol.track
                profile.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(profile, distance_m=t.distance_m, v_limit=t.v_limit_ms, v=np.asarray(sol.out["v"]), cmd_w=np.asarray(sol.cmd_w))
                return {"model_drop_kmh": round(float(drop_from_profile(profile, car)), 2), "lap_s": round(float(sol.lap_time_sim_s), 3),
                        "spare_kj": round(float(sol.soc_end_j - sol.soc0_j) / 1e3, 1)}
    return {"model_drop_kmh": None}


def forecast(year: int, event: str, track, car, fall: float | None, folder: Path) -> dict:
    ratio, source = corner_ratio(event, track)
    out = {"corner_ratio": ratio, "corner_ratio_source": source, "power_fall_kw_per_s": fall or DEFAULT_FALL_KW_PER_S,
           "power_fall_source": "FIA document" if fall else "assumed"}
    for arm in ARMS:
        t, c = race_setup(track, car, ratio, arm, out["power_fall_kw_per_s"])
        out[arm] = solve(t, c, folder / f"{rw.slug(event)}_{arm}.npz")
    drop = out["race"]["model_drop_kmh"]
    return {**out, "status": "predicted" if drop is not None else "not solved", "call": rw.verdict(drop) if drop is not None else None}


def predict(year: int, event: str, race_start: datetime | None):
    import yaml

    from erslens.ingest import load_track
    from erslens.params import load_car_params
    from erslens.strategy import race_rules

    first = rw.read(rw.pred_path(year, event))
    if path_for(year, event).exists() or first is None or first.get("status") != "predicted" or "judged_utc" in first:
        return
    car_file, rules_file, cap_kw, _ = rw.season(year, event)
    folder = ROOT / f"results/raceweek/{year}/{rw.slug(event)}"
    track = load_track(folder / "track" / f"{event}.npz")
    car = race_rules(load_car_params(ROOT / car_file), event, str(ROOT / rules_file)).with_(superclip_max_w=cap_kw * 1e3)
    falls = yaml.safe_load((ROOT / rules_file).read_text()).get("power_fall_kw_per_s") or {}
    result = forecast(year, event, track, car, falls.get(event), folder / "race_inputs")
    now = datetime.now(timezone.utc)
    if race_start is not None and now >= race_start:
        raise RuntimeError(f"{event}: solved after the race had started; nothing written")
    rw.write_new(path_for(year, event), {"event": event, "year": year, "made_utc": now.isoformat(timespec="minutes"),
                                         "protocol": "research log 2026-12-29, RS1-RS3", **result, "code_commit": rw.git_commit()})


def verdicts(pairs: list[tuple[dict, dict]]) -> dict:
    """RS1-RS3 over judged races: pairs of (registered record with its judgement, second record).

    A race whose second lap was not solved counts as a wrong call and is left out of the sizes."""
    rows = [(a["model_drop_kmh"], b["race"]["model_drop_kmh"], a["real_drop_kmh_median"], a["real_clip_share"] >= 0.5, a["right"]) for a, b in pairs]
    solved = [r for r in rows if r[1] is not None]
    s = {"races": len(rows), "solved": len(solved), "calls_first": sum(r[4] for r in rows),
         "calls_second": sum((r[1] >= rw.CLIP_KMH) == r[3] for r in solved)}
    if solved:
        s |= {"error_first_kmh": float(np.mean([abs(r[0] - r[2]) for r in solved])), "error_second_kmh": float(np.mean([abs(r[1] - r[2]) for r in solved]))}
    ratios = [r[1] / r[2] for r in solved if r[3] and r[2] > 0]
    s["size_ratio"] = float(np.median(ratios)) if ratios else None
    if len(rows) >= 10 and ratios:
        s |= {"RS1_held": s["error_second_kmh"] <= 0.8 * s["error_first_kmh"], "RS2_held": s["calls_second"] >= s["calls_first"],
              "RS3_held": 0.67 <= s["size_ratio"] <= 1.5}
    return s


def judged_pairs(year: int) -> list[tuple[dict, dict]]:
    return [(a, b) for a in rw.judged(year, None) if (b := rw.read(path_for(year, a["event"]))) is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["auto", "verdict"])
    ap.add_argument("--year", type=int, default=datetime.now(timezone.utc).year)
    args = ap.parse_args()
    if args.year < 2027:
        print("the second forecast starts with 2027")
        return
    if args.stage == "verdict":
        print(json.dumps(verdicts(judged_pairs(args.year)), indent=2))
        return
    now = datetime.now(timezone.utc)
    for s in rw.sessions_for(args.year):
        if s["session_name"] == "Race" and now < rw._t(s["date_start"]) and rw.pred_path(args.year, s["meeting_name"]).exists():
            predict(args.year, s["meeting_name"], rw._t(s["date_start"]))


if __name__ == "__main__":
    main()
