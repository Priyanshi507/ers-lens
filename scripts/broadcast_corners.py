"""How fast do real cars charge in slow corners? Formula 1's own battery graphic, China 2026, lap 27 (research log, 2026-12-25).

The readings (driver, second of the video, percent) are kept out of the repository; the log says which video and seconds,
so anyone can read them again. Telemetry: a clone of github.com/TracingInsights/2026 at race_inputs.COMMIT.

    python scripts/broadcast_corners.py --readings readings.csv --data ../2026    # -> results/broadcast_corners.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from erslens.jaxsim import params_of, simulate_laps, static_track  # noqa: E402
from erslens.optimal import dp_car, start_at_slowest_point  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.physics import G  # noqa: E402
from race_inputs import ARMS, CAR, COMMIT, OUT, setup  # noqa: E402

LAP, CARS = 27, ("LEC", "HAM")
LABELS_S = {2: 264, 3: 270, 4: 274, 6: 283, 7: 293}   # second of the video at which the corner's name is on screen
FIRST_S, LAST_S = 266, 272                            # turn 2 to just before turn 4
WINDOW_J = 4e6                                        # 100% on the graphic: the battery window of C5.2.9
SHIFTS_S = (-2.5, -1.5, 0.0, 1.0)   # the labels leave the line-up uncertain by about this much
STEP_S = 0.05


def telemetry(data: Path, driver: str) -> tuple[pd.DataFrame, float]:
    show = lambda p: json.loads(subprocess.run(["git", "-C", str(data), "show", f"{COMMIT}:Chinese Grand Prix/Race/{p}"], capture_output=True, check=True).stdout)
    t = show(f"{driver}/{LAP}_tel.json")["tel"]
    f = pd.DataFrame({k: pd.to_numeric(pd.Series(t[k]), errors="coerce") for k in ("time", "speed", "distance", "x", "y")}).dropna()
    laps = show(f"{driver}/laptimes.json")
    c = show("corners.json")
    f.attrs["corner_s"] = {n: float(f.time[((f.x - x) ** 2 + (f.y - y) ** 2).idxmin()]) for n, x, y in zip(c["CornerNumber"], c["X"], c["Y"])}
    return f, float(laps["lST"][laps["lap"].index(LAP)])


def braking_most(f: pd.DataFrame, start: float, end: float, car) -> float:
    """The most a 350 kW motor could store from slowing the car alone between two times, J."""
    t = np.arange(0.0, f.time.max(), STEP_S)
    v = np.convolve(np.pad(np.interp(t, f.time, f.speed) / 3.6, 5, "edge"), np.ones(11) / 11, "valid")
    mass = car.mass_kg + car.fuel_kg
    power = (mass * np.gradient(v, t) + 0.5 * car.rho * car.cda_straight * v**2 + car.crr * mass * G) * v
    inside = (t >= start) & (t < end)
    return float(np.minimum(np.maximum(-power[inside], 0), car.mguk_power_w).sum() * STEP_S * car.eta_harvest)


def model_gain(arm: str, f: pd.DataFrame, start: float, end: float) -> float:
    """What the model's lap puts into the battery between the same two places, J."""
    z = np.load(OUT / f"china_{arm}.npz")
    track, car = setup("China", arm)
    car = dp_car(car).with_(fuel_per_lap_kg=0.0)
    out = simulate_laps(params_of(car), z["cmd_w"], static_track(start_at_slowest_point(track, car), car), car, 1)
    v, soc = np.asarray(out["v"])[0], np.asarray(out["soc"])[0]
    assert np.abs(v - z["v"]).max() < 0.01
    where, length = np.arange(len(v)) / len(v), f.distance.max()
    real = np.interp(where, f.distance / length, f.speed)
    shift = int(np.argmax([np.corrcoef(np.roll(v, k), real)[0, 1] for k in range(len(v))]))
    at = np.interp([start, end], f.time, f.distance) / length
    return float(np.diff(np.interp(at, where, np.roll(soc, shift)))[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readings", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    q = pd.read_csv(args.readings).query("race == 'China' and lap == @LAP").copy()
    q["s"] = [int(m) * 60 + int(s) for m, s in (x.split(":") for x in q.video_time)]
    tel, car = {d: telemetry(args.data, d) for d in CARS}, load_car_params(CAR)
    first = tel[CARS[0]][1]
    offsets = [s - tel[d][0].attrs["corner_s"][n] - (tel[d][1] - first) for d in CARS for n, s in LABELS_S.items()]
    offset = float(np.median(offsets))
    out = {"lap": LAP, "video_minus_lap_s": round(offset, 2), "label_spread_s": [round(min(offsets), 1), round(max(offsets), 1)], "cars": {}}
    for d in CARS:
        f, begin = tel[d]
        r = q[q.driver == d].set_index("s").displayed
        gain, late = (r[LAST_S] - r[FIRST_S]) / 100 * WINDOW_J, begin - first
        span = lambda shift: (FIRST_S - offset - late + shift, LAST_S - offset - late + shift)
        out["cars"][d] = {"percent": [int(r[FIRST_S]), int(r[LAST_S])], "gain_mj": round(gain / 1e6, 2), "gain_kw": round(gain / (LAST_S - FIRST_S) / 1e3),
                          "braking_most_mj": {str(k): round(braking_most(f, *span(k), car) / 1e6, 2) for k in SHIFTS_S},
                          "speed_kmh": [round(float(x)) for x in np.percentile(np.interp(np.arange(*span(0.0), STEP_S), f.time, f.speed), [0, 100])],
                          "model_gain_mj": {a: round(model_gain(a, f, *span(0.0)) / 1e6, 2) for a in ARMS}}
    (ROOT / "results/broadcast_corners.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
