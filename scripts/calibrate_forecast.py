"""Calibrated race forecasts, PF1-PF2 and PS1-PS2 (research log, 2026-12-02).

    python scripts/calibrate_forecast.py

Writes results/calibrated: hindcast.csv (the races the race-week job fits on), loo.csv (each race
forecast from the others) and scores.json.
"""
import json
from pathlib import Path

import hindcast_2026
from erslens.calibrate import leave_one_out, scores

ROOT = Path(__file__).parents[1]
R = ROOT / "results"
OUT = R / "calibrated"


def main():
    h = hindcast_2026.table(R / "fia_fix_calendar_c", R / "multi_rebased_mid/R/race_summary.csv")
    h = h[["event", "model_drop_kmh", "observed_drop_kmh", "clip_share"]]
    OUT.mkdir(parents=True, exist_ok=True)
    h.to_csv(OUT / "hindcast.csv", index=False)
    loo = leave_one_out(h)
    loo.round(6).to_csv(OUT / "loo.csv", index=False)
    s = scores(loo)
    (OUT / "scores.json").write_text(json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in s.items()},
                                                indent=2) + "\n")
    print(loo.round(2).to_string(index=False))
    marks = [("PF1", s["brier"] < s["brier_base_rate"], f"Brier {s['brier']:.4f} vs base rate {s['brier_base_rate']:.4f}"),
             ("PF2", s["brier"] < s["brier_hard_rule"], f"Brier {s['brier']:.4f} vs hard rule {s['brier_hard_rule']:.4f}"),
             ("PS1", s["mae_kmh"] < s["mae_raw_kmh"], f"MAE {s['mae_kmh']:.2f} vs raw {s['mae_raw_kmh']:.2f} km/h"),
             ("PS2", s["covered"] >= 11, f"{s['covered']} of {s['n']} inside the 80% range")]
    for name, ok, text in marks:
        print(f"{name}: {text}: {'held' if ok else 'missed'}")
    print(f"mean width of the 80% range: {s['mean_width_kmh']:.1f} km/h")


if __name__ == "__main__":
    main()
