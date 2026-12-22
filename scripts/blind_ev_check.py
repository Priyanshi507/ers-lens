"""How well erslens.evblind recovers battery energy on simulated electric cars it was not built for.

The simulated cars break the method's assumptions on purpose: wind, efficiency that falls at low load, drag that
rises in corners with lateral load, stated mass and drag that are wrong, and a driver who does not always use full power.

    python scripts/blind_ev_check.py [--cars 300]      # results/blind_ev/check.csv, summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from erslens.evblind import Car, G, estimate, public_quality
from erslens.ingest import load_track

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results/blind_ev"


def simulated_lap(track, rng) -> dict:
    ds, n = track.ds, track.n
    m, cda, crr = rng.uniform(1050, 1450), rng.uniform(0.8, 1.3), rng.uniform(0.011, 0.017)
    drive, regen = rng.uniform(250e3, 600e3), rng.uniform(60e3, 350e3)
    pace, push, grip = rng.uniform(0.70, 0.85), rng.uniform(0.6, 1.0), rng.uniform(12.0, 20.0)
    wind, phase = rng.uniform(0, 6), rng.uniform(0, 2 * np.pi)
    rho, share, aux = rng.uniform(1.14, 1.25), rng.uniform(0.55, 0.95), rng.uniform(1e3, 6e3)
    peak, drop = rng.uniform(0.89, 0.94), rng.uniform(0.02, 0.08)
    v_lim = np.minimum(np.where(np.isfinite(track.v_limit_ms), track.v_limit_ms * pace, 300 / 3.6), 300 / 3.6)
    slope = np.gradient(track.elevation_m, ds) if track.elevation_m is not None else np.zeros(n)
    slope = np.convolve(np.pad(slope, 10, mode="wrap"), np.ones(21) / 21, mode="valid")
    corner = np.isfinite(track.v_limit_ms).astype(float)
    head = wind * np.cos(2 * np.pi * np.arange(n) / n + phase)

    def resist(v, k):
        load = corner[k] * min(1.0, (v / max(v_lim[k], 1.0)) ** 4)
        return 0.5 * rho * cda * (v + head[k]) * abs(v + head[k]) + m * G * (crr + slope[k] + 0.06 * load)

    env = v_lim.copy()
    for _ in range(2):
        for k in range(n - 1, -1, -1):
            env[k] = min(env[k], np.sqrt(env[(k + 1) % n] ** 2 + 2 * grip * ds))
    v = env.copy()
    for _ in range(2):
        for k in range(n):
            f = min(drive * push * peak / max(v[k], 5.0), 0.9 * m * G) - resist(v[k], k)
            v[(k + 1) % n] = min(env[(k + 1) % n], np.sqrt(max(v[k] ** 2 + 2 * f / m * ds, 25.0)))
    nxt = np.roll(v, -1)
    dt = 2 * ds / (v + nxt)
    wheel = np.array([(m * (nxt[k] ** 2 - v[k] ** 2) / (2 * ds) + resist(v[k], k)) * v[k] for k in range(n)])
    eta = peak - drop * np.exp(-np.abs(wheel) / (0.15 * drive))
    power = np.where(wheel > 0, np.minimum(wheel / eta, drive), -np.minimum(-wheel * share, regen) * (eta - 0.03)) + aux
    t = np.r_[0.0, np.cumsum(dt)]
    grid = np.arange(0.0, t[-1], 0.1)
    speed = np.round(np.interp(grid, t, np.r_[v, v[0]] * 3.6) + rng.normal(0, 0.3, len(grid)), 1)
    elev = None if track.elevation_m is None else np.interp(grid, t, np.r_[track.elevation_m, track.elevation_m[0]])
    curve = np.interp(grid, t, np.r_[0.0, np.cumsum(power * dt)] / 3.6e6)
    stated = Car(m * rng.uniform(0.985, 1.015), cda * rng.uniform(0.93, 1.07), drive, regen)
    return {"car": stated, "t": grid, "speed": speed, "elev": elev, "curve": curve,
            "net": float(np.sum(power * dt) / 3.6e6), "drawn": float(np.sum(np.maximum(power, 0) * dt) / 3.6e6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", type=int, default=300)
    n = ap.parse_args().cars
    tracks = sorted((ROOT / "results/tracks").glob("*.npz"))
    rng, rows = np.random.default_rng(20261223), []
    for i in range(n):
        path = tracks[i % len(tracks)]
        s = simulated_lap(load_track(path), rng)
        e = estimate(s["car"], s["t"], s["speed"], s["elev"], seed=i)
        tp, vp = public_quality(s["t"], s["speed"])
        f = estimate(s["car"], tp, vp, None if s["elev"] is None else np.interp(tp, s["t"], s["elev"]), seed=i)
        mid = np.interp(s["t"], e["time_s"], e["curve_kwh"][1])
        rows.append({"circuit": path.stem, "net_true": s["net"], "net_est": e["net_kwh"][1], "net_lo": e["net_kwh"][0],
                     "net_hi": e["net_kwh"][2], "drawn_true": s["drawn"], "drawn_est": e["drawn_kwh"][1],
                     "drawn_lo": e["drawn_kwh"][0], "drawn_hi": e["drawn_kwh"][2],
                     "public_est": f["net_kwh"][1], "public_lo": f["net_kwh"][0], "public_hi": f["net_kwh"][2],
                     "public_true": s["net"], "curve_rms": float(np.sqrt(np.mean((mid - s["curve"]) ** 2)))})
    r = pd.DataFrame(rows)
    out = {"cars": n}
    for k in ("net", "drawn", "public"):
        err = r[f"{k}_est"] / r[f"{k}_true"] - 1
        out[k] = {"median_abs_error": round(float(err.abs().median()), 4), "p90_abs_error": round(float(err.abs().quantile(0.9)), 4),
                  "bias": round(float(err.median()), 4),
                  "inside_80": round(float(((r[f"{k}_true"] >= r[f"{k}_lo"]) & (r[f"{k}_true"] <= r[f"{k}_hi"])).mean()), 3),
                  "half_width": round(float(((r[f"{k}_hi"] - r[f"{k}_lo"]) / 2 / r[f"{k}_est"]).median()), 3)}
    out["curve_rms_share_of_net"] = round(float((r.curve_rms / r.net_true).median()), 4)
    out["net_kwh_range"] = [round(float(r.net_true.min()), 2), round(float(r.net_true.max()), 2)]
    OUT.mkdir(parents=True, exist_ok=True)
    r.round(4).to_csv(OUT / "check.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
