"""Is the model's speed loss too large because its corners are a qualifying lap's? Entry of 2026-12-25 in the research log.

Every solve so far took its corner speeds from the fastest qualifying lap and was compared with race laps. Here the
inputs that differ in a race are measured from clean race laps and nothing is fitted to the speed loss:
  corners  race over qualifying speed, median over the corners of a circuit (braking scales with its square)
  push     the most force real cars put down between 180 and 220 km/h, one number from the four exploration circuits
The last arm also lets the engine charge the battery while the car slows for a corner, as Formula 1's rule guide says they do.

    python scripts/race_inputs.py measure --data ../2026     # clone of github.com/TracingInsights/2026, see COMMIT
    python scripts/race_inputs.py solve "Italian Grand Prix"  # four laps -> results/race_inputs/
    python scripts/race_inputs.py judge                       # RP1-RP5 -> results/race_inputs/summary.json
"""
import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from atlas import TRACKS, legal, slug  # noqa: E402
from atlas_bound import clean_pairs  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.physics import G, braking_envelope  # noqa: E402
from hindcast_2026 import drop_from_profile  # noqa: E402

CAR = ROOT / "configs/car_2026.yaml"   # the car of the hindcast
OUT = ROOT / "results/race_inputs"
INPUTS = ROOT / "configs/race_inputs_2026.json"
COMMIT = "c630979"
EXPLORED = ("Barcelona Grand Prix", "Austria", "Dutch Grand Prix", "China")   # looked at before the predictions
TESTED = ("Japan", "Miami", "Canada", "Monaco Grand Prix", "Belgium", "Italian Grand Prix", "Spanish Grand Prix",
          "Azerbaijan Grand Prix", "Bahrain Grand Prix", "Singapore Grand Prix", "United States Grand Prix", "Mexico City Grand Prix",
          "Las Vegas Grand Prix", "Abu Dhabi Grand Prix")
RACE = {"Japan": "Japanese Grand Prix", "Miami": "Miami Grand Prix", "Canada": "Canadian Grand Prix", "Belgium": "Belgian Grand Prix",
        "Austria": "Austrian Grand Prix", "China": "Chinese Grand Prix"}
OBSERVED = ("results/multi_rebased_mid/R/race_summary.csv", "results/oos_real/R/race_summary.csv",
            "results/raceweek/2026/las-vegas/real/R/race_summary.csv", "results/raceweek/2026/abu-dhabi/real/R/race_summary.csv")
BEFORE_MIAMI = ("China", "Japan")   # 250 kW super-clipping limit
DRIVERS = ("VER", "NOR", "RUS", "LEC", "PIA", "HAM", "ANT", "HAD")
LAPS_PER_DRIVER = 3
CORNER_M = 200.0
SAME_LENGTH, SAME_SHAPE, MIN_LAPS = 0.03, 0.55, 5   # a race lap must be the circuit's length and follow its speed profile
PUSH_KMH = (180, 220)
ARMS = ("qualifying", "corners", "push", "race")
CLIP_KMH, REAL_CLIP = 3.0, 0.5


def race_laps(data: Path, event: str):
    def show(path):
        r = subprocess.run(["git", "-C", str(data), "show", f"{COMMIT}:{RACE.get(event, event)}/Race/{path}"], capture_output=True)
        return json.loads(r.stdout) if r.returncode == 0 else None

    for driver in DRIVERS:
        table = show(f"{driver}/laptimes.json")
        laps = sorted({lap for pair in clean_pairs(table) for lap in pair}) if table else []
        for i in np.unique(np.linspace(0, len(laps) - 1, LAPS_PER_DRIVER + 2).astype(int)[1:-1]) if laps else []:
            tel = show(f"{driver}/{laps[i]}_tel.json")
            if tel is None:
                continue
            s, v, throttle = (np.array([np.nan if x in (None, "None") else float(x) for x in tel["tel"][k]]) for k in ("distance", "speed", "throttle"))
            good = np.isfinite(s) & np.isfinite(v) & np.isfinite(throttle)
            if good.sum() > 100 and np.all(np.diff(s[good]) >= 0):
                yield s[good], v[good] / 3.6, throttle[good]


def corner_ratios(limit_ms: np.ndarray, race_ms: np.ndarray, reach: int) -> np.ndarray:
    """Race over qualifying speed at each corner that is the slowest point within reach; both minima are taken over that
    window, so a small shift in distance between the two sources does not matter."""
    limit = np.where(np.isfinite(limit_ms), limit_ms, np.inf)
    n, ratios, last = len(limit), [], -10 * reach
    for i in range(n):
        window = np.arange(i - reach, i + reach + 1) % n
        if np.isfinite(limit[i]) and limit[i] <= limit[window].min() and i - last > reach:
            ratios.append(race_ms[window].min() / limit[i])
            last = i
    return np.array(ratios)


def lined_up(track, car, laps) -> list[np.ndarray]:
    """Each race lap's speed at the track's points, shifted to where it follows the track best: the sources start the lap at different places."""
    shape = np.minimum(braking_envelope(track, car), 95.0)
    shape = np.fft.rfft((shape - shape.mean()) / shape.std())
    out = []
    for s, v, _ in laps:
        if abs(s[-1] / track.length_m - 1) > SAME_LENGTH:
            continue
        speed = np.interp(track.distance_m / track.length_m, s / s[-1], v)
        alike = np.fft.irfft(shape * np.conj(np.fft.rfft((speed - speed.mean()) / speed.std())), track.n) / track.n
        if alike.max() >= SAME_SHAPE:
            out.append(np.roll(speed, int(alike.argmax())))
    return out


def push_newtons(laps, car) -> np.ndarray:
    """(speed km/h, force N) over 60 m stretches at full throttle; level road and the straight-line drag are assumed."""
    mass, rows = car.mass_kg + car.fuel_kg / 2, []
    for s, v, throttle in laps:
        x = np.arange(0.0, s[-1], 10.0)
        speed, flat = np.interp(x, s, v), np.interp(x, s, throttle) >= 99
        for i in range(len(x) - 6):
            if flat[i:i + 7].all():
                a, u = np.polyfit(x[i:i + 7], speed[i:i + 7] ** 2 / 2, 1)[0], speed[i:i + 7].mean()
                rows.append((u * 3.6, mass * a + 0.5 * car.rho * car.cda_straight * u**2 + car.crr * mass * G))
    return np.array(rows)


def measure(data: Path) -> dict:
    car, out, push = load_car_params(CAR), {}, []
    for event in EXPLORED + TESTED:
        track, laps = load_track(TRACKS / f"{event}.npz"), list(race_laps(data, event))
        speeds = lined_up(track, car, laps)
        if len(speeds) < MIN_LAPS:
            print(f"{event}: {len(speeds)} of {len(laps)} race laps follow the track, not measured", flush=True)
            continue
        r = corner_ratios(track.v_limit_ms, np.median(speeds, axis=0), round(CORNER_M / track.ds))
        out[event] = {"race_laps": len(speeds), "of": len(laps), "corners": len(r), "corner_ratio": round(float(np.median(r)), 3),
                      "quartiles": np.percentile(r, [25, 75]).round(3).tolist()}
        print(event, out[event], flush=True)
        if event in EXPLORED:
            f = push_newtons(laps, car)
            push += [np.percentile(f[(f[:, 0] >= k) & (f[:, 0] < k + 20), 1], 90) for k in range(*PUSH_KMH, 20)]
    return {"source": f"github.com/TracingInsights/2026 at {COMMIT}", "push_n": round(float(np.median(push)), -2), "circuits": out}


def setup(event: str, arm: str):
    from erslens.strategy import race_rules

    x = json.loads(INPUTS.read_text())
    ratio = 1.0 if arm == "qualifying" else x["circuits"][event]["corner_ratio"]
    base = load_car_params(CAR)
    base = base.with_(superclip_max_w=250e3 if event in BEFORE_MIAMI else 350e3, brake_g_low=base.brake_g_low * ratio**2,
                      brake_g_high=base.brake_g_high * ratio**2, traction_max_n=x["push_n"] if arm in ("push", "race") else base.traction_max_n,
                      engine_charges_in_corners=arm == "race")
    track = load_track(TRACKS / f"{event}.npz")
    return replace(track, v_limit_ms=track.v_limit_ms * ratio), legal(race_rules(base, event), event)


def solve(event: str):
    from erslens.power_fall import lap_ok, solve_restarting

    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        track, car = setup(event, arm)
        sol, coarser = solve_restarting(track, car, 0.5 * car.es_capacity_j)
        ok = lap_ok(sol, coarser)
        if sol is not None:
            t = sol.track
            np.savez_compressed(OUT / f"{slug(event)}_{arm}.npz", distance_m=t.distance_m, v_limit=t.v_limit_ms, v=np.asarray(sol.out["v"]),
                                cmd_w=np.asarray(sol.cmd_w), lap_s=sol.lap_time_sim_s, ok=ok)
        print(f"{event} {arm}: {'ok' if ok else 'NOT ok'}", flush=True)


def table() -> pd.DataFrame:
    seen = pd.concat(pd.read_csv(ROOT / p) for p in OBSERVED).drop_duplicates("event").set_index("event")
    rows = []
    for event in EXPLORED + TESTED:
        real, row = seen.loc[RACE.get(event, event)], {"event": event, "tested": event in TESTED}
        row |= {"clip_share": real.clip_share, "real_kmh": real.drop_kmh_median}
        for arm in ARMS:
            path = OUT / f"{slug(event)}_{arm}.npz"
            row[f"{arm}_ok"] = path.exists() and bool(np.load(path)["ok"])
            row[f"{arm}_kmh"] = drop_from_profile(path, setup(event, arm)[1]) if row[f"{arm}_ok"] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def verdicts(t: pd.DataFrame) -> dict:
    """RP1-RP5 as registered, on the tested races only. A failed lap is a wrong call and is left out of the sizes."""
    t = t[t.tested]
    clips = t.clip_share >= REAL_CLIP
    s = {"races": len(t), "clipping_races": int(clips.sum()), "laps_ok": {a: int(t[f"{a}_ok"].sum()) for a in ARMS}}
    for a in ARMS:
        d = t[f"{a}_kmh"]
        s |= {f"{a}_size_ratio": float((d / t.real_kmh)[clips].median()), f"{a}_error_kmh": float((d - t.real_kmh).abs().mean()),
              f"{a}_calls": int((d.notna() & ((d >= CLIP_KMH) == clips)).sum()),
              f"{a}_spearman": float(spearmanr(d, t.real_kmh, nan_policy="omit")[0])}
    both = t[t.race_ok & t.qualifying_ok]
    s["both_error_kmh"] = {a: float((both[f"{a}_kmh"] - both.real_kmh).abs().mean()) for a in ("qualifying", "race")}
    s["RP1_held"] = s["laps_ok"]["race"] >= 13
    s["RP2_held"] = 0.67 <= s["race_size_ratio"] <= 1.5
    s["RP3_held"] = s["both_error_kmh"]["race"] <= 0.6 * s["both_error_kmh"]["qualifying"]
    s["RP4_held"] = s["race_calls"] >= 12 and s["race_calls"] >= s["qualifying_calls"]
    s["RP5_held"] = s["race_spearman"] >= 0.6
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["measure", "solve", "judge"])
    ap.add_argument("event", nargs="?")
    ap.add_argument("--data", type=Path)
    args = ap.parse_args()
    if args.step == "measure":
        INPUTS.write_text(json.dumps(measure(args.data), indent=1) + "\n")
    elif args.step == "solve":
        solve(args.event)
    else:
        t = table()
        t.round(2).to_csv(OUT / "drops.csv", index=False)
        s = verdicts(t)
        (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        print(t.round(1).to_string(index=False), json.dumps(s, indent=2), sep="\n")


if __name__ == "__main__":
    main()
