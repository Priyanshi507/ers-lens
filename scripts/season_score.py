"""Season pass marks S1-S5 for the race-week forecasts (2027 protocol, research log 2026-12-02).

    python scripts/season_score.py --year 2027
"""
import argparse
import json

from scipy.stats import binom

import raceweek

MIN_RACES = 10


def rows(year: int) -> list[dict]:
    out = []
    for r in raceweek.judged(year, None):
        c = r.get("calibrated")
        if c is None:
            continue
        before = raceweek.measured_before(raceweek._t(r["made_utc"]))
        base = float((before.clip_share >= 0.5).mean())
        out.append({"event": r["event"], "clipped": r["real_clip_share"] >= 0.5, "p_clip": c["p_clip"],
                    "base_rate": base, "majority_clip": base >= 0.5, "call_clip": r["call"] == "clip",
                    "size_err": abs(c["size_kmh"] - r["real_drop_kmh_median"]),
                    "raw_err": abs(r["model_drop_kmh"] - r["real_drop_kmh_median"]), "inside_80": r["inside_80"],
                    "inside_adaptive": r.get("inside_adaptive")})
    return out


def score(rs: list[dict]) -> dict:
    n = len(rs)
    if n == 0:
        return {"n": 0}
    mean = lambda f: sum(map(f, rs)) / n  # noqa: E731
    k = sum(r["inside_80"] for r in rs)
    s = {"n": n,
         "brier": mean(lambda r: (r["p_clip"] - r["clipped"]) ** 2),
         "brier_base_rate": mean(lambda r: (r["base_rate"] - r["clipped"]) ** 2),
         "brier_hard_rule": mean(lambda r: (r["call_clip"] - r["clipped"]) ** 2),
         "call_right": mean(lambda r: r["call_clip"] == r["clipped"]),
         "majority_right": mean(lambda r: r["majority_clip"] == r["clipped"]),
         "mae_kmh": mean(lambda r: r["size_err"]), "mae_raw_kmh": mean(lambda r: r["raw_err"]),
         "inside_80": k, "p_k_or_fewer": float(binom.cdf(k, n, 0.8)),
         "inside_adaptive": sum(bool(r["inside_adaptive"]) for r in rs if r["inside_adaptive"] is not None)}
    marks = {"S1": s["brier"] < s["brier_base_rate"], "S2": s["brier"] < s["brier_hard_rule"],
             "S3": s["call_right"] > s["majority_right"], "S4": s["mae_kmh"] < s["mae_raw_kmh"],
             "S5": s["p_k_or_fewer"] >= 0.05}
    s["marks"] = {m: ("held" if ok else "not held") if n >= MIN_RACES else "too few races to judge"
                  for m, ok in marks.items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2027)
    s = score(rows(ap.parse_args().year))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
