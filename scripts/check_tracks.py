"""Each saved track's length against the FIA centreline length of its circuit (configs/overtake_2026.yaml).

A lap built from car data runs about 1% short of the centreline (the racing line and the integration);
a track outside LOW..HIGH was built from a lap whose car data is incomplete or wrong.

    python scripts/check_tracks.py
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erslens.ingest import load_track  # noqa: E402

LOW, HIGH = 0.975, 1.02


def ratios(tracks: Path, config: Path) -> dict:
    events = yaml.safe_load(config.read_text())["events"]
    out = {}
    for path in sorted(tracks.glob("*.npz")):
        centreline = events.get(path.stem, {}).get("centreline_m")
        if centreline:
            out[path.stem] = load_track(path).length_m / centreline
    return out


def main() -> int:
    bad = 0
    for event, r in ratios(ROOT / "results" / "tracks", ROOT / "configs" / "overtake_2026.yaml").items():
        ok = LOW <= r <= HIGH
        bad += not ok
        print(f"{event:28s} {r:.3f}{'' if ok else '  OUTSIDE ' + str(LOW) + '-' + str(HIGH)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
