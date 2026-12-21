"""ERS-Lens Gauge, design D1 and amendments GA1 and D1a (docs/research_log.md, 2026-12-20).

    python scripts/gauge.py levels   --event China   # nine solver laps (GPU: ERSLENS_DP_BACKEND=cuda)
    ERSLENS_SOURCE=openf1 python scripts/gauge.py corners  --event China   # corner distances, frozen with the code
    ERSLENS_SOURCE=openf1 python scripts/gauge.py features --event China
    python scripts/gauge.py fit      --event China
    python scripts/gauge.py score    --readings data/gauge/readings_2026.csv   # every race in the file

levels, corners, features and fit read no broadcast reading. score runs once, after the code is frozen
(tag gauge-g0-frozen) and the readings file's SHA-256 is in the research log; it refuses otherwise.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from erslens import gauge as g  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gauge"
CORNERS = ROOT / "configs" / "gauge_corners_2026.yaml"
CAR = ROOT / "configs" / "car_2026_q_low.yaml"
YEAR = 2026
# The G0 order after amendment GA2: Australia's OpenF1 lap table is incomplete, so it cannot be measured.
EVENTS = {"China": "2026-03-15", "Japan": "2026-03-29", "Hungarian Grand Prix": "2026-07-26"}
TOW_S = 1.0
TRAPS = ("i1_speed", "i2_speed", "st_speed")   # OpenF1 laps: official timing speeds at three fixed points
TRAP_MAX_RESIDUAL_KMH = 3.0
TRAP_GRID_M = 5.0
# Overtake eligibility is read from 4 s interval samples; line timing alone carries about 0.1 s of noise
# (research log 2026-12-08/09), so a car this close at the Detection Line is treated as possibly enabled.
OVERTAKE_MARGIN_S = 0.25
NEAREST_S = 5.0
START = 4          # B1: race_plan's start level, 2 MJ
FROZEN_TAG = "gauge-g0-frozen"
FROZEN_FILES = ["src/erslens/gauge.py", "scripts/gauge.py", "scripts/gauge_readings.py", str(CORNERS.relative_to(ROOT))]


def slug(event: str) -> str:
    return event.lower().replace(" ", "_")


def levels(event: str) -> None:
    from erslens.ingest import load_track
    from erslens.optimal import dp_car, solve_refined
    from erslens.params import load_car_params
    from erslens.physics import braking_envelope
    from erslens.strategy import race_rules, solution_ok

    car = race_rules(load_car_params(CAR), event)
    assert car.es_capacity_j == g.LEVELS_J[-1], "levels assume the 4 MJ window"
    track = load_track(ROOT / "results" / "tracks" / f"{event}.npz")
    saved = {}
    # solve_refined runs at half the car's fuel (optimal.race_car), so these give full, half and no race fuel.
    for name, fuel_kg in (("", car.fuel_kg), ("_start", 2 * car.fuel_kg), ("_end", 0.0)):
        fc = car.with_(fuel_kg=fuel_kg)
        k = int(np.argmin(braking_envelope(track, dp_car(fc))))   # where solve_refined starts this lap
        if not name:
            d_slow_m = float(track.distance_m[k])
        speed, charge, lap_s, gap_s, ok = [], [], [], [], []
        for lv in g.LEVELS_J:
            sol = solve_refined(track, fc, soc0_frac=lv / car.es_capacity_j)
            speed.append(np.roll(sol.out["v"] * 3.6, k))
            charge.append(np.roll(sol.out["soc"], k))
            lap_s.append(sol.lap_time_sim_s)
            gap_s.append(sol.optimality_gap_s)
            ok.append(solution_ok(sol))
            print(f"{event} fuel {fuel_kg / 2:g} kg: {lv / 1e6:g} MJ lap {lap_s[-1]:.3f} s, gap {gap_s[-1]:.3f} s, "
                  f"{'ok' if ok[-1] else 'NOT ok'}", flush=True)
        saved.update({f"speed_kmh{name}": np.array(speed), f"lap_s{name}": np.array(lap_s),
                      f"gap_s{name}": np.array(gap_s), f"ok{name}": np.array(ok)})
        if not name:
            saved["charge_j"] = np.array(charge)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{slug(event)}_levels.npz", distance_m=track.distance_m, d_slow_m=d_slow_m,
             length_m=float(track.length_m), race_fuel_kg=float(car.fuel_kg), **saved)


def corner_distances(ref_xy: np.ndarray, ref_d: np.ndarray, corners: list[dict]) -> dict:
    """Lap distance of each corner marker: the reference-lap point nearest to it, as FastF1's
    CircuitInfo.add_marker_distance does."""
    out = {}
    for c in corners:
        xy = np.array([c["trackPosition"]["x"], c["trackPosition"]["y"]], float)
        i = int(np.argmin(((ref_xy - xy) ** 2).sum(axis=1)))
        out[f"T{int(c['number'])}{c.get('letter') or ''}"] = round(float(ref_d[i]), 1)
    return out


def corners(event: str) -> None:
    import requests

    from erslens import openf1

    key_q = openf1.session_key(YEAR, pd.Timestamp(EVENTS[event]), "Q")
    session = openf1.get("sessions", ("session_key", key_q))[0]
    url = f"https://api.multiviewer.app/api/v1/circuits/{session['circuit_key']}/{YEAR}"
    res = requests.get(url, timeout=60, headers={"User-Agent": "ers-lens research"})
    res.raise_for_status()
    ref, xy, _ = reference_lap_xy(key_q)
    table = corner_distances(xy, ref["distance_m"].to_numpy(), res.json()["corners"])
    saved = yaml.safe_load(CORNERS.read_text()) if CORNERS.exists() else {}
    saved[event] = {"source": url, "reference_length_m": round(float(ref["distance_m"].iloc[-1]), 1),
                    "corners": table}
    CORNERS.write_text(yaml.safe_dump(saved, sort_keys=False))
    print(f"{event}: {len(table)} corners -> {CORNERS.relative_to(ROOT)}")
    for name, d in table.items():
        print(f"  {name}: {d:.0f} m")


def reference_lap_xy(key_q: int):
    """The qualifying reference lap (openf1.reference_lap) with its x, y position at each sample."""
    from erslens import openf1
    from erslens.ingest import POS_UNIT_M

    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    lap, _, _ = openf1.reference_choice(key_q)
    start = pd.Timestamp(lap["date_start"])
    pad = pd.Timedelta(2, unit="s")
    end = start + pd.to_timedelta(lap["lap_duration"], unit="s")
    loc = pd.DataFrame(openf1.get("location", ("session_key", key_q), ("driver_number", int(lap["driver_number"])),
                                  ("date>", (start - pad).isoformat()), ("date<", (end + pad).isoformat())))
    t = (pd.to_datetime(loc["date"], utc=True, format="ISO8601") - start).dt.total_seconds().to_numpy()
    order = np.argsort(t)
    ts = ref["time_s"].to_numpy()
    xy = np.column_stack([np.interp(ts, t[order], loc[c].to_numpy(float)[order]) for c in ("x", "y")])
    return ref, xy, start


def location_m(text: str, table: dict, length_m: float) -> float:
    """Lap distance of a reading's location: a corner ("T5"), the midpoint going forward from one corner to
    another ("T5-T6"), or "main straight", the midpoint from the last corner to the first across the Control
    Line."""
    if text == "main straight":
        a, b = max(table.values()), min(table.values()) + length_m
    elif "-" in text:
        x, y = text.split("-")
        a, b = table[x], table[y]
        b = b + length_m if b < a else b
    else:
        return float(table[text])
    return float(((a + b) / 2) % length_m)


def windows_of(table: pd.DataFrame) -> list[tuple[float, float]]:
    """A straight that crosses the Control Line keeps only its part after the line, since laps are cut there."""
    return [(float(r.start_m), float(r.end_m)) if r.end_m > r.start_m else (0.0, float(r.end_m))
            for r in table.itertuples()]


def nearest_interval(iv: pd.DataFrame, t: pd.Timestamp) -> float | None:
    """The car's interval to the car ahead at time t, from the nearest OpenF1 sample within NEAREST_S; None if
    there is no sample that close. A lapped car's "+1 LAP" is not a number, so it reads as far away."""
    if iv.empty:
        return None
    i = int(np.argmin(np.abs((iv["date"] - t).dt.total_seconds().to_numpy())))
    if abs((iv["date"].iloc[i] - t).total_seconds()) > NEAREST_S:
        return None
    v = iv["interval"].iloc[i]
    return float("inf") if pd.isna(v) else float(v)


def at_distance(ref: pd.DataFrame, w: pd.Series, d_m: float) -> pd.Timestamp:
    lap_s = (w["end"] - w["start"]).total_seconds()
    return w["start"] + pd.to_timedelta(g.seconds_into(ref["distance_m"].to_numpy(), ref["time_s"].to_numpy(),
                                                       d_m, lap_s), unit="s")


def locate_points(key_q: int, ref_len: float) -> tuple[np.ndarray, list]:
    """Where each official timing speed is taken (amendments D1e, D1f), from the qualifying session's valid
    laps whose car data integrates to the reference length: qualifying laps are driven flat out, alone,
    and are what the reference lap and the straights already come from."""
    from erslens import openf1

    q = pd.DataFrame(openf1.get("laps", ("session_key", key_q)))
    valid = openf1.valid_laps(q, openf1.deleted_laps(openf1.get("race_control", ("session_key", key_q))))
    valid = valid.drop_duplicates(["driver_number", "lap_number"]).set_index(["driver_number", "lap_number"])
    have = {name: [] for name in TRAPS}
    for d in openf1.drivers(key_q).itertuples():
        tel = openf1.driver_race(key_q, d.name_acronym)
        if tel.empty:
            continue
        for n, lap in tel.groupby("lap"):
            k = (int(d.driver_number), int(n))
            if k not in valid.index or not g.length_ok(float(lap["distance_m"].iloc[-1]), ref_len):
                continue
            for name in TRAPS:
                x = valid.loc[k, name] if name in valid else np.nan
                if pd.notna(x):
                    have[name].append(((lap["distance_m"].to_numpy(), lap["speed_kmh"].to_numpy()), float(x)))
    grid = np.arange(0.0, ref_len, TRAP_GRID_M)
    points, located = np.full(len(TRAPS), np.nan), []
    for j, name in enumerate(TRAPS):
        if len(have[name]) < 20:
            located.append((name, None, None, len(have[name])))
            continue
        d_m, resid = g.locate_point([lap for lap, _ in have[name]], np.array([x for _, x in have[name]]), grid)
        located.append((name, d_m, resid, len(have[name])))
        if resid <= TRAP_MAX_RESIDUAL_KMH:
            points[j] = d_m
    return points, located


def features(event: str) -> None:
    from erslens import openf1
    from erslens import overtake as ot
    from erslens import pu_health as ph
    from erslens.ingest import POS_UNIT_M
    from erslens.pu_bins import wet_laps

    date = pd.Timestamp(EVENTS[event])
    key, key_q = openf1.session_key(YEAR, date, "R"), openf1.session_key(YEAR, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    ref_len = float(ref["distance_m"].iloc[-1])
    table = ot.straights(ref["distance_m"].to_numpy(), ref["speed_kmh"].to_numpy(), ref["throttle"].to_numpy(),
                         centreline_m=ref_len, alt_sectors=[])
    windows = windows_of(table)
    cfg = yaml.safe_load((ROOT / "configs" / "overtake_2026.yaml").read_text())["events"][event]
    laps = openf1.race_laps(key)
    messages = openf1.get("race_control", ("session_key", key))
    session_end = openf1.lap_windows(laps)["end"].max()
    periods = ph.neutral_periods(messages, session_end)
    enabled = ot.enabled_intervals(messages, session_end)
    n_laps = int(laps["lap_number"].max())
    tels, rows = {}, []
    for d in openf1.drivers(key).itertuples():
        tel = openf1.driver_race(key, d.name_acronym)
        if not tel.empty:
            tels[int(d.driver_number)] = (d.name_acronym, tel)
    wet = wet_laps(pd.concat([t[["lap", "compound"]].drop_duplicates() for _, t in tels.values()]))
    cars = sorted(tels)
    Y = np.full((len(cars), n_laps, len(windows) + len(TRAPS), len(g.FEATURES)), np.nan)
    clean = []
    for ci, number in enumerate(cars):
        acronym, tel = tels[number]
        win = openf1.lap_windows(laps[laps["driver_number"] == number]).set_index("lap_number")
        win = win[~win.index.duplicated()]
        iv = pd.DataFrame(openf1.get("intervals", ("session_key", key), ("driver_number", number)))
        if not iv.empty:
            iv["date"] = pd.to_datetime(iv["date"], utc=True, format="ISO8601")
            iv["interval"] = pd.to_numeric(iv["interval"], errors="coerce")
            iv = iv.sort_values("date").reset_index(drop=True)
        by_lap = {int(n): lap.reset_index(drop=True) for n, lap in tel.groupby("lap")}
        placed = {n: g.length_ok(float(lap["distance_m"].iloc[-1]), ref_len) for n, lap in by_lap.items()}
        overtake = set()
        for n, lap in by_lap.items():
            if n not in win.index:
                continue
            if placed[n]:
                t_det = ot.line_time(lap, win.loc[n, "start"], cfg["centreline_m"], cfg["detection_line_m"])
            else:
                t_det = at_distance(ref, win.loc[n], cfg["detection_line_m"] * ref_len / cfg["centreline_m"])
            if not any(a <= t_det <= b for a, b in enabled):
                continue
            gap = nearest_interval(iv, t_det)
            if gap is None or gap < cfg["detection_gap_s"] + OVERTAKE_MARGIN_S:
                overtake |= {n, n + 1}    # activated after the Detection Line, used into the next lap
        for n, lap in by_lap.items():
            w = win.loc[n] if n in win.index else None
            reason = ("lap 1" if n == 1 else "no lap window" if w is None
                      else "pit" if bool(lap["pit_in"].iloc[0] or lap["pit_out"].iloc[0])
                      else "SC/VSC/red" if ph.overlaps(w["start"], w["end"], periods)
                      else "wet" if n in wet else "Overtake" if n in overtake else "")
            status = {}
            if not reason:
                clean.append((ci, number, n, w, lap if placed[n] else None, iv))
                for k, (a, b) in enumerate(windows):
                    if not placed[n]:
                        status[f"s{k}"] = "bad_distance"
                        continue
                    t0 = w["start"] + pd.to_timedelta(float(np.interp(a, lap["distance_m"], lap["time_s"])), unit="s")
                    gap = nearest_interval(iv, t0)
                    if gap is None or gap < TOW_S:
                        status[f"s{k}"] = "no interval" if gap is None else "tow"
                        continue
                    got, why = g.window_features(lap["distance_m"].to_numpy(), lap["speed_kmh"].to_numpy(), a, b,
                                                     rpm=lap["rpm"].to_numpy())
                    status[f"s{k}"] = "used" if got else why
                    if got:
                        Y[ci, n - 1, k] = got
            rows.append({"car": number, "driver": acronym, "lap": n, "excluded": reason, **status})
    value = laps.drop_duplicates(["driver_number", "lap_number"]).set_index(["driver_number", "lap_number"])
    points, located = locate_points(key_q, ref_len)
    by_key = {(r["car"], r["lap"]): r for r in rows}
    for ci, number, n, w, lap, iv in clean:
        row = by_key[(number, n)]
        for j, name in enumerate(TRAPS):
            col = len(windows) + j
            if np.isnan(points[j]):
                row[f"t_{name}"] = "unlocated"
                continue
            x = value.loc[(number, n), name] if (number, n) in value.index else np.nan
            if pd.isna(x):
                row[f"t_{name}"] = "no value"
                continue
            if lap is not None:
                t0 = w["start"] + pd.to_timedelta(float(np.interp(points[j], lap["distance_m"], lap["time_s"])), unit="s")
            else:
                t0 = at_distance(ref, w, points[j])
            gap = nearest_interval(iv, t0)
            if gap is None or gap < TOW_S:
                row[f"t_{name}"] = "no interval" if gap is None else "tow"
                continue
            row[f"t_{name}"] = "used"
            Y[ci, n - 1, col, 0] = float(x)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{slug(event)}_features.npz", cars=np.array(cars), drivers=np.array([tels[c][0] for c in cars]),
             Y=Y, windows=np.array(windows), points_m=points, point_names=np.array(TRAPS), reference_length_m=ref_len,
             straight_ends_m=table["end_m"].to_numpy(dtype=float))
    report = pd.DataFrame(rows)
    report.to_csv(OUT / f"{slug(event)}_laps.csv", index=False)
    print(f"{event}: {len(cars)} cars, {n_laps} laps, straights "
          + ", ".join(f"{a:.0f}-{b:.0f} m" for a, b in windows))
    print(report["excluded"].replace("", "used").value_counts().to_string())
    for k in range(len(windows)):
        if f"s{k}" in report:
            counts = report[f"s{k}"].value_counts()
            print(f"straight {k} ({windows[k][0]:.0f}-{windows[k][1]:.0f} m): "
                  + ", ".join(f"{s} {c}" for s, c in counts.items()))
    print(f"laps whose car data integrates within {g.LAP_LENGTH_TOL:.0%} of the reference: "
          f"{sum(r.get('s0') not in ('bad_distance',) for r in rows if not r['excluded'])} of "
          f"{sum(1 for r in rows if not r['excluded'])} clean laps")
    for name, d_m, resid, n_have in located:
        where = "too few laps" if d_m is None else (f"at {d_m:.0f} m, median miss {resid:.1f} km/h, "
                                                     + ("used" if resid <= TRAP_MAX_RESIDUAL_KMH else "not used"))
        counts = report[f"t_{name}"].value_counts() if f"t_{name}" in report else pd.Series(dtype=int)
        print(f"timing point {name} ({n_have} qualifying laps with a value): {where}; "
              + ", ".join(f"{s} {c}" for s, c in counts.items()))
    print(f"straight-laps with features: {int(np.isfinite(Y[:, :, :len(windows), 0]).sum())}, "
          f"timing-point readings: {int(np.isfinite(Y[:, :, len(windows):, 0]).sum())}")
    print(f"cars with no telemetry: {sorted(set(openf1.drivers(key)['name_acronym']) - {a for a, _ in tels.values()})}")


def frozen(event: str) -> None:
    """Every run of equal speeds that made `features` refuse a straight, with the other channels over the
    same samples. A stale record repeats every channel; a car holding its speed on a straight does not
    hold its rpm to the unit. Diagnostic only: it changes no file the fit reads."""
    from erslens import openf1

    date = pd.Timestamp(EVENTS[event])
    key = openf1.session_key(YEAR, date, "R")
    ft = np.load(OUT / f"{slug(event)}_features.npz")
    report = pd.read_csv(OUT / f"{slug(event)}_laps.csv")
    windows = [tuple(w) for w in ft["windows"]]
    rows = []
    for acronym, hits in report.groupby("driver"):
        cols = [f"s{k}" for k in range(len(windows)) if f"s{k}" in hits]
        hits = hits[hits[cols].isin(["frozen_channel", "stale_speed", "frozen_record"]).any(axis=1)]
        if hits.empty:
            continue
        tel = openf1.driver_race(key, acronym)
        for r in hits.itertuples():
            lap = tel[tel["lap"] == r.lap]
            for k, (a, b) in enumerate(windows):
                if getattr(r, f"s{k}", None) not in ("frozen_channel", "stale_speed", "frozen_record"):
                    continue
                w = lap[(lap["distance_m"] >= a) & (lap["distance_m"] <= b)]
                v = w["speed_kmh"].to_numpy()
                for i, j in g.equal_runs(v, g.STALE_RUN):
                    run = w.iloc[i:j + 1]
                    rows.append({"driver": acronym, "lap": r.lap, "straight": k, "samples": j - i + 1,
                                 "speed_kmh": v[i], "below_window_max_kmh": float(v.max() - v[i]),
                                 "rpm_values": run["rpm"].nunique(), "throttle_values": run["throttle"].nunique(),
                                 "gear_values": run["gear"].nunique(), "ends_window": j == len(v) - 1,
                                 "seconds": float(run["time_s"].iloc[-1] - run["time_s"].iloc[0])})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{slug(event)}_frozen_runs.csv", index=False)
    if out.empty:
        print(f"{event}: no refused straights")
        return
    stale = out["rpm_values"] == 1
    near = out["below_window_max_kmh"] <= 2
    print(f"{event}: {len(out)} runs on {out.groupby(['driver', 'lap', 'straight']).ngroups} refused straight-laps")
    print(f"  rpm also frozen: {int(stale.sum())}; within 2 km/h of the window's top speed: {int(near.sum())}; "
          f"both: {int((stale & near).sum())}; reach the window's end: {int(out['ends_window'].sum())}")
    print(out[["samples", "seconds", "below_window_max_kmh", "rpm_values"]].describe().round(2).to_string())


def carcheck(event: str) -> None:
    """How each car's race data lines up with its laps: sample spacing, repeated timestamps and speeds, the
    integrated lap length against the qualifying reference, and the lap's top speed against its official
    speed trap. Diagnostic only."""
    from erslens import openf1
    from erslens.ingest import POS_UNIT_M

    date = pd.Timestamp(EVENTS[event])
    key, key_q = openf1.session_key(YEAR, date, "R"), openf1.session_key(YEAR, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    ref_len = float(ref["distance_m"].iloc[-1])
    laps = openf1.race_laps(key)
    rows = []
    for d in openf1.drivers(key).itertuples():
        number = int(d.driver_number)
        car = openf1._car(key, number)
        if car.empty:
            continue
        dt = car["date"].diff().dt.total_seconds().to_numpy()[1:]
        same = (car["speed"].to_numpy()[1:] == car["speed"].to_numpy()[:-1])
        mine = laps[(laps["driver_number"] == number) & laps["lap_duration"].notna()]
        tel = openf1.driver_race(key, d.name_acronym)
        per_lap = tel.groupby("lap").agg(length_m=("distance_m", "last"), top_kmh=("speed_kmh", "max")) if len(tel) else None
        st = mine.set_index("lap_number")["st_speed"] if "st_speed" in mine else pd.Series(dtype=float)
        both = per_lap.join(st, how="inner").dropna() if per_lap is not None else pd.DataFrame()
        rows.append({"driver": d.name_acronym, "samples": len(car), "median_dt_s": float(np.median(dt)),
                     "repeated_time": float(np.mean(dt == 0)), "dt_over_1s": float(np.mean(dt > 1.0)),
                     "repeated_speed": float(np.mean(same)),
                     "lap_length_ratio": float(np.median(per_lap["length_m"]) / ref_len) if per_lap is not None else np.nan,
                     "top_minus_trap_kmh": float(np.median(both["top_kmh"] - both["st_speed"])) if len(both) else np.nan})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"{slug(event)}_carcheck.csv", index=False)
    print(f"{event}: reference lap {ref_len:.0f} m")
    print(out.round(3).to_string(index=False))


def trace(event: str) -> None:
    """Speed against lap distance for six clean laps of the driver with the most, every sample shown, with
    the qualifying reference lap and each lap's official timing speeds. Diagnostic only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from erslens import openf1
    from erslens.ingest import POS_UNIT_M

    date = pd.Timestamp(EVENTS[event])
    key, key_q = openf1.session_key(YEAR, date, "R"), openf1.session_key(YEAR, date, "Q")
    ref, _ = openf1.reference_lap(key_q, POS_UNIT_M)
    report = pd.read_csv(OUT / f"{slug(event)}_laps.csv")
    clean = report[report["excluded"].isna()]
    acronym = clean["driver"].value_counts().index[0]
    picked = clean[clean["driver"] == acronym]["lap"].to_numpy()
    picked = picked[np.linspace(0, len(picked) - 1, min(6, len(picked))).astype(int)]
    tel = openf1.driver_race(key, acronym)
    laps = openf1.race_laps(key)
    number = int(report[report["driver"] == acronym]["car"].iloc[0])
    mine = laps[laps["driver_number"] == number].set_index("lap_number")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(ref["distance_m"], ref["speed_kmh"], color="0.6", lw=2, label="qualifying reference lap")
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(picked)))
    for n, c in zip(picked, colors):
        lap = tel[tel["lap"] == n]
        ax.plot(lap["distance_m"], lap["speed_kmh"], ".-", ms=2.5, lw=0.6, color=c, label=f"lap {n}")
        for name, mark in zip(TRAPS, ("v", "s", "^")):
            x = mine[name].get(n, np.nan) if name in mine else np.nan
            if pd.notna(x):
                ax.plot(lap["distance_m"].iloc[-1] + 60, x, mark, color=c, ms=6, clip_on=False)
        print(f"lap {n}: {len(lap)} samples, {lap['distance_m'].iloc[-1]:.0f} m, top {lap['speed_kmh'].max():.0f} km/h, "
              + ", ".join(f"{name} {mine[name].get(n, np.nan)}" for name in TRAPS if name in mine))
    ax.set_xlabel("lap distance (m)")
    ax.set_ylabel("speed (km/h)")
    ax.set_title(f"{event} race, {acronym}: car speed by lap distance; markers right of each lap are its "
                 "timing speeds (v i1, s i2, ^ trap)", fontsize=9, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    out = OUT / f"{slug(event)}_trace.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out.relative_to(ROOT)}")


def fit(event: str, fuel_scale: float = 1.0) -> None:
    lv = np.load(OUT / f"{slug(event)}_levels.npz")
    ft = np.load(OUT / f"{slug(event)}_features.npz")
    scale = float(lv["length_m"]) / float(ft["reference_length_m"])
    windows = [(a * scale, b * scale) for a, b in ft["windows"]]
    if "speed_kmh_start" not in lv:
        raise SystemExit(f"{event}: levels file has no full- and no-fuel laps; run `gauge.py levels` again (D1c)")
    bad = [k for k in ("ok", "ok_start", "ok_end") if not np.all(lv[k])]
    if bad:
        raise SystemExit(f"{event}: a solver lap failed its checks ({', '.join(bad)}); not fitting")
    points = ft["points_m"] * scale if "points_m" in ft.files else np.array([])
    F_mid, F_start, F_end = (np.concatenate([g.level_features(lv["distance_m"], lv[k], windows),
                                             g.point_features(lv["distance_m"], lv[k], points)], axis=1)
                             for k in ("speed_kmh", "speed_kmh_start", "speed_kmh_end"))
    Y = {int(c): ft["Y"][i] for i, c in enumerate(ft["cars"])}
    F = g.fuel_features(F_start, F_mid, F_end, ft["Y"].shape[1], float(lv["race_fuel_kg"]), fuel_scale)
    tag = "" if fuel_scale == 1.0 else f"_fuel{fuel_scale:g}x"
    res = g.fit(Y, F)
    cars = [int(c) for c in ft["cars"]]
    np.savez(OUT / f"{slug(event)}{tag}_posterior.npz", cars=np.array(cars), F=F, sigma=res.sigma,
             gamma=np.array([res.gamma[c] for c in cars]), xi=np.array([res.xi[c] for c in cars]))
    rows = []
    for c, d in zip(cars, ft["drivers"]):
        for i, gam in enumerate(res.gamma[c]):
            rows.append({"car": c, "driver": str(d), "lap": i + 1,
                         **{f"q{int(q * 100)}_mj": g.weighted_quantile(g.LEVELS_J, gam, q) / 1e6 for q in (0.1, 0.5, 0.9)}})
    charge = pd.DataFrame(rows)
    charge.to_csv(OUT / f"{slug(event)}{tag}_lap_charge.csv", index=False)
    summary = {"event": event, "fuel_scale": fuel_scale, "loglik": res.loglik, "iterations": res.iterations,
               "sigma_kmh": res.sigma.round(3).tolist(),
               "level_features_mid_fuel": np.round(F_mid, 2).tolist(),
               "fuel_effect_kmh_median": float(np.nanmedian(F_end - F_start)),
               "modes_per_car": {str(c): len(res.modes[c]) for c in cars},
               "mean_top_posterior": float(np.mean([res.gamma[c].max(axis=1).mean() for c in cars]))}
    primary = OUT / f"{slug(event)}_lap_charge.csv"
    if tag and primary.exists():
        base = pd.read_csv(primary)
        both = base.merge(charge, on=["car", "lap"], suffixes=("", "_s"))
        diff = both["q50_mj_s"] - both["q50_mj"]
        early, late = both["lap"] <= both["lap"].max() / 3, both["lap"] > 2 * both["lap"].max() / 3
        summary["against_primary"] = {"median_abs_q50_change_mj": float(diff.abs().median()),
                                      "mean_q50_change_first_third_mj": float(diff[early].mean()),
                                      "mean_q50_change_last_third_mj": float(diff[late].mean())}
    (OUT / f"{slug(event)}{tag}_fit.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "level_features_mid_fuel"}, indent=1))


def frozen_inputs() -> list[Path]:
    """The saved files the score reads (amendment GA3): each race's solver levels, features and posterior."""
    return [OUT / f"{slug(e)}_{kind}.npz" for e in EVENTS for kind in ("levels", "features", "posterior")]


def unrecorded(paths: list[Path], log_text: str) -> list[str]:
    """Names of the files whose SHA-256 is missing from the research log, or that do not exist."""
    return [p.name for p in paths if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() not in log_text]


def record(event: str | None = None) -> int:
    """Amendment GA3: append to the research log a dated entry with the SHA-256 of every file the score
    reads and of the corner table, to be committed and tagged as the freeze."""
    missing = [p.name for p in frozen_inputs() + [CORNERS] if not p.exists()]
    if missing:
        print(f"refused: missing {', '.join(missing)}")
        return 3
    import datetime

    lines = [f"- {p.relative_to(ROOT)}: {hashlib.sha256(p.read_bytes()).hexdigest()}"
             for p in frozen_inputs() + [CORNERS]]
    entry = (f"\n## {datetime.date.today().isoformat()}: ERS-Lens Gauge frozen (tag {FROZEN_TAG})\n\n"
             "The files the G1 score reads, by SHA-256 (amendment GA3). The score refuses if any differs, if the\n"
             "Gauge code or corner table differs from the tag, or if the readings file's SHA-256 is not in this log.\n"
             "No broadcast reading had been transcribed when this entry was written.\n\n" + "\n".join(lines) + "\n")
    with (ROOT / "docs" / "research_log.md").open("a") as f:
        f.write(entry)
    print(entry)
    return 0


def refused(readings: Path) -> str | None:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    if git("rev-parse", "-q", "--verify", f"refs/tags/{FROZEN_TAG}").returncode != 0:
        return f"no tag {FROZEN_TAG}: freeze the code first"
    if git("diff", "--quiet", FROZEN_TAG, "--", *FROZEN_FILES).returncode != 0:
        return f"the Gauge code or corner table differs from {FROZEN_TAG}"
    log_text = (ROOT / "docs" / "research_log.md").read_text()
    changed = unrecorded(frozen_inputs(), log_text)
    if changed:
        return f"not the frozen files (SHA-256 not in docs/research_log.md): {', '.join(changed)}"
    sha = hashlib.sha256(readings.read_bytes()).hexdigest()
    if sha not in log_text:
        return f"the readings file's SHA-256 {sha} is not in docs/research_log.md"
    return None


def distance_since_straight(d: float, ends: np.ndarray, length_m: float) -> float:
    return float(np.min((d - ends) % length_m))


def spearman(x, y) -> float:
    """An undefined correlation (one side all equal) counts as 0 (amendment D1a)."""
    import warnings

    from scipy.stats import spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(x, y).statistic
    return 0.0 if not np.isfinite(r) else float(r)


def reading_rows(event: str, df: pd.DataFrame) -> list[dict]:
    lv = np.load(OUT / f"{slug(event)}_levels.npz")
    ft = np.load(OUT / f"{slug(event)}_features.npz")
    post = np.load(OUT / f"{slug(event)}_posterior.npz")
    table = yaml.safe_load(CORNERS.read_text())[event]
    ref_len = float(ft["reference_length_m"])
    scale = float(lv["length_m"]) / ref_len
    car_of = {str(d): i for i, d in enumerate(ft["drivers"])}
    rows = []
    for r in df.itertuples():
        d_ref = location_m(r.location, table["corners"], ref_len)
        d = d_ref * scale
        if r.driver in car_of:
            i = car_of[r.driver]
            vals, w = g.reading_samples(post["gamma"][i], post["xi"][i], int(r.lap), d, lv["charge_j"],
                                        lv["distance_m"], float(lv["d_slow_m"]), float(lv["length_m"]))
        else:   # no telemetry for this car: the prior only
            vals = np.array([np.interp(d, lv["distance_m"], lv["charge_j"][s]) for s in range(len(g.LEVELS_J))])
            w = np.full(len(vals), 1.0 / len(vals))
        rows.append({"race": event, "driver": r.driver, "lap": int(r.lap), "location": r.location,
                     "displayed": float(r.displayed),
                     "gauge_q10_mj": g.weighted_quantile(vals, w, 0.1) / 1e6,
                     "gauge_mj": g.weighted_quantile(vals, w, 0.5) / 1e6,
                     "gauge_q90_mj": g.weighted_quantile(vals, w, 0.9) / 1e6,
                     "b1_mj": float(np.interp(d, lv["distance_m"], lv["charge_j"][START])) / 1e6,
                     "b2_m": distance_since_straight(d_ref, ft["straight_ends_m"], ref_len)})
    return rows


def power(event: str) -> None:
    """Amendment D1h: how well this race's fit could recover charge it did not see, with the race's own
    solver features (fuel scale 1), fitted noise and pattern of readings. Uses no broadcast reading."""
    lv = np.load(OUT / f"{slug(event)}_levels.npz")
    ft = np.load(OUT / f"{slug(event)}_features.npz")
    summary = json.loads((OUT / f"{slug(event)}_fit.json").read_text())
    scale = float(lv["length_m"]) / float(ft["reference_length_m"])
    windows = [(a * scale, b * scale) for a, b in ft["windows"]]
    points = ft["points_m"] * scale if "points_m" in ft.files else np.array([])
    F_mid, F_start, F_end = (np.concatenate([g.level_features(lv["distance_m"], lv[k], windows),
                                             g.point_features(lv["distance_m"], lv[k], points)], axis=1)
                             for k in ("speed_kmh", "speed_kmh_start", "speed_kmh_end"))
    F = g.fuel_features(F_start, F_mid, F_end, ft["Y"].shape[1], float(lv["race_fuel_kg"]))
    usable = ~np.isnan(F).any(axis=(0, 1))
    F = np.where(usable[None, None], F, 0.0)
    seen = np.isfinite(ft["Y"]) & usable[None, None]
    res = g.recovery(F, np.array(summary["sigma_kmh"]), seen)
    out = {"event": event, **{k: dict(zip(("mean", "min", "max"), v)) for k, v in res.items()}}
    (OUT / f"{slug(event)}_power.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def score(readings: Path, n_perm: int = 10000) -> int:
    """G1 over every clear reading in the file, all its races pooled (G0 counts them together)."""
    import gauge_readings as gr

    why = refused(readings)
    if why:
        print(f"refused: {why}")
        return 3
    counts = gr.check(readings)
    df = pd.read_csv(readings)
    df = df[df["clarity"] == "clear"]
    rows = []
    for event in EVENTS:
        if (df["race"] == event).any():
            rows += reading_rows(event, df[df["race"] == event])
    out = pd.DataFrame(rows)
    shown = out["displayed"].to_numpy()
    rho = {k: spearman(out[c], shown) for k, c in (("gauge", "gauge_mj"), ("b1", "b1_mj"), ("b2", "b2_m"))}
    rng = np.random.default_rng(0)
    perm = np.array([spearman(out["gauge_mj"], rng.permutation(shown)) for _ in range(n_perm)])
    p = float((1 + np.sum(perm >= rho["gauge"])) / (1 + n_perm))
    held = bool(counts["gate_g0"] and rho["gauge"] >= 0.5 and rho["gauge"] >= rho["b1"] + 0.1
                and rho["gauge"] >= rho["b2"] + 0.1)
    covered = []
    for i in range(len(out)):
        rest = out.drop(index=i)
        if rest["gauge_mj"].nunique() < 2:
            break
        slope, icpt = np.polyfit(rest["gauge_mj"], rest["displayed"], 1)
        lo, hi = sorted(icpt + slope * out.loc[i, ["gauge_q10_mj", "gauge_q90_mj"]].to_numpy(float))
        covered.append(lo <= out.loc[i, "displayed"] <= hi)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {"races": sorted(out["race"].unique().tolist()), "commit": commit, "g0": counts,
              "n_clear": len(out), "spearman": rho, "gauge_permutation_p": p, "g1_held": held,
              "coverage_80_reported": float(np.mean(covered)) if covered else None}
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "readings_scored.csv", index=False)
    (OUT / "g1.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["levels", "corners", "features", "frozen", "carcheck", "trace", "fit", "power", "record", "score"])
    ap.add_argument("--event", default="China", choices=list(EVENTS))
    ap.add_argument("--readings", type=Path, default=ROOT / "data" / "gauge" / "readings_2026.csv")
    ap.add_argument("--fuel-scale", type=float, default=1.0,
                    help="fit only: multiply the solver's fuel effect (D1g sensitivity fit; scoring uses 1)")
    args = ap.parse_args()
    if args.step == "score":
        return score(args.readings)
    if args.step == "record":
        return record()
    if args.step == "fit":
        return fit(args.event, args.fuel_scale)
    {"levels": levels, "corners": corners, "features": features, "frozen": frozen, "carcheck": carcheck, "trace": trace, "power": power}[args.step](args.event)
    return 0


if __name__ == "__main__":
    sys.exit(main())
