"""Overtake audit, stage 1: who had Overtake on which stretch, and checks V1 and V2.

Writes no speed by Overtake status. For each race in configs/overtake_2026.yaml: every car's time
and gap at the Detection Line, its gap at the next Control Line crossing (for V1), the periods race
control enabled Overtake, eligibility for the stretch from that lap's Activation Line to the next,
and the reference lap's straights with zone, rule bound and needed offset (research log 2026-12-08).

    python scripts/overtake_audit.py [--events "Miami" "Abu Dhabi Grand Prix"]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from erslens import openf1
from erslens import overtake as ot
from erslens.ingest import POS_UNIT_M, event_info
from erslens.params import load_car_params

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "overtake"
YEAR = 2026
V1_WITHIN_S = 3.0
V1_PASS_S = 0.10


def slug(event: str) -> str:
    return event.lower().replace(" grand prix", "").replace(" ", "-")


def crossings(key: int, cfg: dict) -> pd.DataFrame:
    c, d, a = cfg["centreline_m"], cfg["detection_line_m"], cfg["activation_line_m"]
    laps = openf1.race_laps(key).copy()
    laps["date_start"] = ot.line_crossings(laps).map(lambda x: None if pd.isna(x) else x.isoformat())
    pit_laps = {(int(p["driver_number"]), int(p["lap_number"])) for p in openf1.get("pit", ("session_key", key))
                if p.get("lap_number") is not None}
    rows = []
    for number, driver_laps in laps.groupby("driver_number"):
        car = openf1._car(key, int(number))
        if car.empty:
            continue
        for lap in openf1.lap_windows(driver_laps).itertuples(index=False):
            tel = openf1.slice_lap(car, lap.start, lap.end)
            if tel is None:
                continue
            rows.append({"driver_number": int(number), "lap": int(lap.lap_number), "line": lap.start,
                         "t_det": ot.line_time(tel, lap.start, c, d), "t_act": ot.line_time(tel, lap.start, c, a),
                         "pit_out": bool(lap.is_pit_out_lap), "pit_in": (int(number), int(lap.lap_number)) in pit_laps})
    if not rows:
        raise LookupError("no car data for any lap")
    return pd.DataFrame(rows).sort_values(["driver_number", "lap"]).reset_index(drop=True)


def eligibility(c: pd.DataFrame, intervals, gap_s: float) -> pd.DataFrame:
    c = c.copy()
    c["gap_s"] = ot.gaps_ahead(c["t_det"])
    nxt = c.groupby("driver_number")[["lap", "line", "t_act", "pit_in", "pit_out"]].shift(-1)
    c["gap_line_s"] = ot.gaps_ahead(c["line"]).groupby(c["driver_number"]).shift(-1)
    c["t_act_next"] = nxt["t_act"]
    next_lap = nxt["lap"] == c["lap"] + 1
    pit_next = nxt["pit_in"].astype("boolean").fillna(True) | nxt["pit_out"].astype("boolean").fillna(True)
    clean = next_lap & (c["lap"] > 1) & ~c["pit_in"] & ~pit_next.astype(bool)
    c["enabled"] = [bool(ok) and ot.enabled_through(t0, t1, intervals)
                    for ok, t0, t1 in zip(next_lap, c["t_det"], c["t_act_next"])]
    c["usable"] = clean & c["enabled"] & c["gap_s"].notna()
    c["eligible"] = c["usable"] & (c["gap_s"] < gap_s)
    return c


def v2_violations(c: pd.DataFrame, messages: list[dict]) -> int:
    """Eligible stretches that a disabling message falls inside, or that start before the first
    OVERTAKE ENABLED; counted from the messages directly, not from enabled_intervals."""
    msgs = ot.overtake_messages(messages)
    first_on = next((m["date"] for m in msgs if ot.ENABLE.search(m["message"])), None)
    offs = [m["date"] for m in msgs if not ot.ENABLE.search(m["message"])]
    bad = 0
    for r in c[c["eligible"]].itertuples(index=False):
        if first_on is None or r.t_det < first_on or any(r.t_det <= t <= r.t_act_next for t in offs):
            bad += 1
    return bad


def straights_with_references(key_q: int, cfg: dict, car) -> pd.DataFrame:
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    st = ot.straights(ref["distance_m"].to_numpy(), ref["speed_kmh"].to_numpy(), ref["throttle"].to_numpy(),
                      cfg["centreline_m"], cfg["alt_sectors"])
    if st.empty:
        return st
    base = cfg["curves"] == "base"
    bound = lambda r, k: (0.0 if r.zone == "alt" else ot.rule_bound_kmh(r.v_entry_kmh, r.length_m, car, k)) \
        if base else np.nan  # noqa: E731
    st["rule_bound_kmh"] = [bound(r, 1.0) for r in st.itertuples()]
    st["rule_bound_low_drag_kmh"] = [bound(r, 0.9) for r in st.itertuples()]
    st["rule_bound_high_drag_kmh"] = [bound(r, 1.1) for r in st.itertuples()]
    st["needed_kmh"] = [ot.needed_offset_kmh(r.v_top_kmh, r.length_m) for r in st.itertuples()]
    return st


def iso(ts) -> str | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).isoformat(timespec="milliseconds")


def v1_differences(c: pd.DataFrame) -> pd.Series:
    near = c[c["gap_line_s"] < V1_WITHIN_S].dropna(subset=["gap_s", "gap_line_s"])
    return (near["gap_s"] - near["gap_line_s"]).abs()


def run_event(event: str, cfg: dict, car) -> tuple[dict, pd.Series]:
    date = event_info(YEAR, event)[1]
    key = openf1.session_key(YEAR, date, "R")
    messages = openf1.get("race_control", ("session_key", key))
    c = crossings(key, cfg)
    intervals = ot.enabled_intervals(messages, end=c["line"].max() + pd.Timedelta(10, unit="min"))
    c = eligibility(c, intervals, cfg["detection_gap_s"])
    st = straights_with_references(openf1.session_key(YEAR, date, "Q"), cfg, car)

    out = OUT / slug(event)
    out.mkdir(parents=True, exist_ok=True)
    table = c.drop(columns=["line", "t_act"]).copy()
    for col in ("t_det", "t_act_next"):
        table[col] = table[col].map(iso)
    table.round(3).to_csv(out / "eligibility.csv", index=False)
    st.round(1).to_csv(out / "straights.csv", index=False)
    pd.DataFrame([{"date": iso(m["date"]), "message": m["message"]} for m in ot.overtake_messages(messages)]) \
        .to_csv(out / "overtake_messages.csv", index=False)

    diff = v1_differences(c)
    return {"event": event, "status": "measured", "cars": int(c["driver_number"].nunique()),
            "crossings": len(c), "usable": int(c["usable"].sum()), "eligible": int(c["eligible"].sum()),
            "enabled_periods": len(intervals),
            "overtake_messages": sum(bool(ot.ENABLE.search(m["message"])) for m in ot.overtake_messages(messages)),
            "v1_n": len(diff), "v1_median_s": round(float(diff.median()), 3) if len(diff) else None,
            "v2_violations": v2_violations(c, messages),
            "straights_overtake": int((st["zone"] == "overtake").sum()) if len(st) else 0,
            "straights_alt": int((st["zone"] == "alt").sum()) if len(st) else 0}, diff


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "overtake_2026.yaml"))["events"]
    car = load_car_params(ROOT / "configs" / "car_2026.yaml")
    rows, diffs = [], []
    for event in args.events or list(cfg):
        if cfg[event]["detection_line_m"] is None:
            rows.append({"event": event, "status": "left out: lines TBC (amendment A3)"})
            continue
        try:
            row, diff = run_event(event, cfg[event], car)
            rows.append(row)
            diffs.append(diff)
        except LookupError as e:
            rows.append({"event": event, "status": f"not loaded: {e}"})
        print(rows[-1], flush=True)
    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "validation.csv", index=False)
    done = summary[summary["status"] == "measured"]
    every = pd.concat(diffs) if diffs else pd.Series(dtype=float)
    pooled = {"races_measured": len(done), "v1_n": len(every),
              "v1_median_s": round(float(every.median()), 3) if len(every) else None,
              "v1_worst_race_median_s": float(done["v1_median_s"].max()) if len(done) else None,
              "v2_violations": int(done["v2_violations"].sum()) if len(done) else None}
    pooled["v1_pass"] = pooled["v1_median_s"] is not None and pooled["v1_median_s"] <= V1_PASS_S
    pooled["v2_pass"] = pooled["v2_violations"] == 0
    (OUT / "validation.json").write_text(json.dumps(pooled, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps(pooled, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
