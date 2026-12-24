"""Repeats the blind battery test on the public Laguna Seca recording and draws it (research log, 2026-12-24).

    git clone https://github.com/adrianco/r-tesla-telemetry
    python scripts/blind_ev_public.py r-tesla-telemetry/telemetry-v1-2020-10-09-11_56_58.csv

The estimate was sealed in results/blind_ev_tesla/sealed.json before the battery column was opened; this checks that the same input still gives it.
"""
import argparse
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

OUT = ROOT / "results" / "blind_ev_tesla"
LAPS = (2, 3, 4)                       # the complete laps
COLUMNS = {"Lap": "lap", "Elapsed Time (ms)": "ms", "Speed (MPH)": "mph", "Latitude (decimal)": "lat", "Longitude (decimal)": "lon",
           "Throttle Position (%)": "throttle", "Power Level (KW)": "kw"}


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path).rename(columns=lambda c: c.strip()).rename(columns=COLUMNS)[list(COLUMNS.values())]
    d["kw"] *= np.sign(d.kw[d.throttle > 90].median())
    d = d[d.lap.isin(LAPS)]
    lat, lon = d.lat.mean(), d.lon.mean()
    d = d.assign(time_s=d.ms / 1e3, speed_kmh=d.mph * 1.609344, x_m=(d.lon - lon) * 111320 * np.cos(np.radians(lat)), y_m=(d.lat - lat) * 110540)
    return d.groupby(["lap", "time_s"], as_index=False).mean()


def measured(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"lap": lap, "net_kwh": np.trapezoid(g.kw, g.time_s) / 3600} for lap, g in d.groupby("lap")])


def draw(d: pd.DataFrame, car: Car, path: Path) -> None:
    fig, axes = plt.subplots(1, len(LAPS), figsize=(10, 3.6), sharey=True)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    d = load(ap.parse_args().recording)
    sealed = json.loads((OUT / "sealed.json").read_text())
    car = Car(**sealed["car"])
    again = seal(d, car)
    same = all(np.allclose(again["laps"][k][q], v[q], atol=1e-3) for k, v in sealed["laps"].items() for q in v)
    print("the same input gives the sealed estimate:", same)
    m = measured(d)
    m.round(4).to_csv(OUT / "measured.csv", index=False)
    result = score(sealed, m)
    (OUT / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    draw(d, car, ROOT / "docs" / "blind_battery_test.png")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
