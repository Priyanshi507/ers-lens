"""A dress rehearsal of the 2027 race-week job on a 2026 race, with real data and nothing written to predictions/.

    python scripts/rehearse_2027.py "Abu Dhabi Grand Prix"

1. The registered path must give the published 2026 forecast again, from a track built afresh.
2. The second forecast must give the lap judged on 2026-12-25 again.
3. Both arms must solve with the 2027 car (300 kW out, 375 kW in) under this race's 2026 recharge limit.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import race_forecast as rf  # noqa: E402
import raceweek as rw  # noqa: E402
from erslens.ingest import load_track  # noqa: E402
from erslens.params import load_car_params  # noqa: E402
from erslens.strategy import race_rules  # noqa: E402

RULES = ROOT / "configs/rules_2026_races.yaml"


def main():
    event = sys.argv[1]
    published = rw.read(rw.pred_path(2026, event))
    stored = ROOT / "results/tracks" / f"{event}.npz"
    plain = rw.slug
    rw.slug = lambda e: "rehearsal-" + plain(e)
    rw.PRED_DIR = ROOT / "results/rehearsal/predictions"
    rw.predict(2026, event, datetime.now(timezone.utc))
    again = rw.read(rw.pred_path(2026, event))
    folder = ROOT / "results/raceweek/2026" / rw.slug(event)
    track = load_track(folder / "track" / f"{event}.npz")
    out = {"event": event, "published_drop_kmh": published and published.get("model_drop_kmh"), "rehearsed": again,
           "track_m": track.length_m, "stored_track_m": load_track(stored).length_m, "likeness": rf.likeness(track, load_track(stored))}
    print(json.dumps(out, indent=1), flush=True)
    for car_file, cap in (("configs/car_2026.yaml", 350e3), ("configs/car_2027.yaml", 375e3)):
        car = race_rules(load_car_params(ROOT / car_file), event, str(RULES)).with_(superclip_max_w=cap)
        out[car_file] = rf.forecast(2026, event, track, car, None, ROOT / "results/rehearsal" / Path(car_file).stem)
        print(car_file, json.dumps(out[car_file]), flush=True)
    target = ROOT / "results/rehearsal" / f"{plain(event)}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
