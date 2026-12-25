"""The blind battery test on two public Laguna Seca recordings of a Tesla (research log, 2026-12-24 and 2026-12-25).

    git clone https://github.com/adrianco/r-tesla-telemetry
    git clone https://github.com/adrianco/rs-tesla-telemetry
    python scripts/blind_ev_public.py october r-tesla-telemetry/telemetry-v1-2020-10-09-11_56_58.csv
    python scripts/blind_ev_public.py june rs-tesla-telemetry/example/telemetry-v1-2020-06-12-16_04_32.csv

Each estimate was sealed before the battery column was opened (--seal, which does not read that column); without it, this checks
that the same input still gives the sealed estimate and scores it.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from blind_ev import score, seal  # noqa: E402
from erslens.evblind import Car, estimate  # noqa: E402

SESSIONS = {"october": (ROOT / "results/blind_ev_tesla", (2, 3, 4)), "june": (ROOT / "results/blind_ev_tesla_june", tuple(range(1, 12)))}   # complete laps
CAR = Car(mass_kg=1928.0, cda_m2=0.51, drive_max_w=380e3, regen_max_w=100e3)
COLUMNS = {"Lap": "lap", "Elapsed Time (ms)": "ms", "Speed (MPH)": "mph", "Latitude (decimal)": "lat", "Longitude (decimal)": "lon",
           "Throttle Position (%)": "throttle", "Power Level (KW)": "kw"}


def load(path: Path, laps: tuple, battery: bool = True) -> pd.DataFrame:
    wanted = {k: v for k, v in COLUMNS.items() if battery or v != "kw"}
    d = pd.read_csv(path, usecols=lambda c: c.strip() in wanted).rename(columns=lambda c: c.strip()).rename(columns=wanted)
    if battery:
        d["kw"] *= np.sign(d.kw[d.throttle > 90].median())
    d = d[d.lap.isin(laps)]
    lat, lon = d.lat.mean(), d.lon.mean()
    d = d.assign(time_s=d.ms / 1e3, speed_kmh=d.mph * 1.609344, x_m=(d.lon - lon) * 111320 * np.cos(np.radians(lat)), y_m=(d.lat - lat) * 110540)
    return d.groupby(["lap", "time_s"], as_index=False).mean()


def measured(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"lap": lap, "net_kwh": np.trapezoid(g.kw, g.time_s) / 3600} for lap, g in d.groupby("lap")])


def draw(d: pd.DataFrame, car: Car, path: Path) -> None:
    fig, axes = plt.subplots(1, d.lap.nunique(), figsize=(10, 3.6), sharey=True)
    for ax, (lap, g) in zip(axes, d.groupby("lap")):
        e = estimate(car, g.time_s.to_numpy(), g.speed_kmh.to_numpy(), x=g.x_m.to_numpy(), y=g.y_m.to_numpy())
        lo, mid, hi = e["curve_kwh"]
        step = np.diff(g.time_s, prepend=g.time_s.iloc[0])
        ax.fill_between(e["time_s"], lo, hi, color="#9ec5f4", lw=0, label="estimate from speed, 80% range")
        ax.plot(e["time_s"], mid, color="#2a78d6", lw=1.6, label="estimate from speed")
        ax.plot(g.time_s, np.cumsum(g.kw * step) / 3600, color="#0b0b0b", lw=1.6, label="measured by the car")
        ax.set_title(f"Lap {lap}", loc="left", fontsize=11)
        ax.set_xlabel("time in the lap (s)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("battery energy used (kWh)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def draw_laps(path: Path) -> None:
    """Every lap of both recordings: the sealed 80% range, its median and the measurement."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={"width_ratios": [11, 3]})
    for ax, session, title in zip(axes, ("june", "october"), ("June 2020: eleven laps", "October 2020: three")):
        folder, laps = SESSIONS[session]
        sealed = json.loads((folder / "sealed.json").read_text())["laps"]
        lo, mid, hi = np.array([sealed[str(lap)]["net_kwh"] for lap in laps]).T
        m = pd.read_csv(folder / "measured.csv").set_index("lap").net_kwh.reindex(laps)
        ax.vlines(laps, lo, hi, color="#9ec5f4", lw=9, label="estimate from speed, 80% range")
        ax.scatter(laps, mid, marker="_", s=90, color="#2a78d6", lw=2, zorder=3, label="its median")
        ax.scatter(laps, m, s=26, color="#0b0b0b", edgecolor="white", lw=0.8, zorder=4, label="measured by the car")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xticks(laps)
        ax.set_xlim(laps[0] - 0.7, laps[-1] + 0.7)
        ax.set_xlabel("lap", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(1.5, 4.7)
    axes[0].set_ylabel("battery energy per lap (kWh)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncols=3, handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", choices=SESSIONS)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--seal", action="store_true")
    args = ap.parse_args()
    out, laps = SESSIONS[args.session]
    d = load(args.recording, laps, battery=not args.seal)
    path = out / "sealed.json"
    if args.seal:
        if path.exists():
            raise SystemExit(f"{path} exists; a sealed estimate is never overwritten")
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seal(d, CAR), indent=1) + "\n")
        print(hashlib.sha256(path.read_bytes()).hexdigest())
        return 0
    sealed = json.loads(path.read_text())
    again = seal(d, Car(**sealed["car"]))
    same = all(np.allclose(again["laps"][k][q], v[q], atol=1e-3) for k, v in sealed["laps"].items() for q in v)
    print("the same input gives the sealed estimate:", same)
    m = measured(d)
    m.round(4).to_csv(out / "measured.csv", index=False)
    result = score(sealed, m)
    (out / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    if args.session == "october":
        draw(d, CAR, ROOT / "docs" / "blind_battery_test.png")
    draw_laps(ROOT / "docs" / "blind_battery_laps.png")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
