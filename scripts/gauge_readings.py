"""Broadcast battery readings for the ERS-Lens Gauge pilot (G0, research log 2026-12-20).

The readings file stays in data/gauge/ (ignored by git) until the gauge code is frozen; only its
SHA-256 and the gate counts are committed, so the model cannot be tuned on it.

    python scripts/gauge_readings.py template          # writes the empty file once (data/gauge/readings_2026.csv)
    python scripts/gauge_readings.py check             # validates it, prints counts and SHA-256
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "gauge" / "readings_2026.csv"
RACES = ("China", "Japan", "Hungarian Grand Prix")   # the G0 order after amendment GA2
COLUMNS = ["race", "driver", "lap", "location", "displayed", "unit", "source_url", "video_time",
           "clarity", "note"]
UNITS = {"percent", "bar_estimate_percent"}
CLARITY = {"clear", "partial"}
# Turn numbers as the circuit map gives them (configs/gauge_corners_2026.yaml): a corner, a stretch from one
# corner to the next, or the main straight across the Control Line.
LOCATION = re.compile(r"^(T\d+[A-Z]?(-T\d+[A-Z]?)?|main straight)$")
MIN_READINGS = 15
MIN_DRIVERS = 4


def check(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"columns must be exactly {COLUMNS}, found {reader.fieldnames}")
        rows = list(reader)
    errors = []
    for i, r in enumerate(rows, start=2):
        if r["race"] not in RACES:
            errors.append(f"line {i}: race must be one of {list(RACES)}")
        if not r["driver"].strip() or len(r["driver"].strip()) != 3 or not r["driver"].isupper():
            errors.append(f"line {i}: driver must be a three-letter code such as NOR")
        if not r["lap"].strip().isdigit():
            errors.append(f"line {i}: lap must be a whole number")
        try:
            value = float(r["displayed"])
            if not 0 <= value <= 100:
                errors.append(f"line {i}: displayed must be 0-100")
        except ValueError:
            errors.append(f"line {i}: displayed must be a number")
        if not LOCATION.match(r["location"]):
            errors.append(f"line {i}: location must be a corner such as T5, a stretch such as T5-T6, "
                          "or main straight")
        if r["unit"] not in UNITS:
            errors.append(f"line {i}: unit must be one of {sorted(UNITS)}")
        if r["clarity"] not in CLARITY:
            errors.append(f"line {i}: clarity must be one of {sorted(CLARITY)}")
        if not r["source_url"].startswith("https://"):
            errors.append(f"line {i}: source_url must be an https link")
    if errors:
        raise ValueError("\n".join(errors))
    clear = [r for r in rows if r["clarity"] == "clear"]
    drivers = sorted({r["driver"] for r in clear})
    return {
        "rows": len(rows),
        "clear": len(clear),
        "clear_drivers": len(drivers),
        "gate_g0": len(clear) >= MIN_READINGS and len(drivers) >= MIN_DRIVERS,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["template", "check"])
    ap.add_argument("--file", type=Path, default=DEFAULT)
    args = ap.parse_args()
    if args.command == "template":
        if args.file.exists():
            print(f"{args.file} already exists; not overwritten")
            return 1
        args.file.parent.mkdir(parents=True, exist_ok=True)
        with args.file.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLUMNS)
        print(f"wrote {args.file}")
        return 0
    try:
        result = check(args.file)
    except (ValueError, FileNotFoundError) as exc:
        print(exc)
        return 1
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
