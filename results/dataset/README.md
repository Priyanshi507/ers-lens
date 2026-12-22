# ERS-Lens 2026: battery clipping measured in every Formula 1 race

How much speed each 2026 Formula 1 car lost at full throttle on the longest straight, lap by lap,
in 16 races, with each car's team and power unit maker, the FIA's energy limit for each race, a
physics model's call for each race, and the race-by-race forecasts, each made before that race's data was opened.

In 2026 the car's battery state is not in the public timing feed. A car that runs out of electric
energy on a straight keeps full throttle but stops gaining speed, or loses it ("clipping"); that
speed loss can be measured from public speed and throttle data. This dataset is that measurement.

## Files

| File | One row per | Rows |
| --- | --- | --- |
| `races.csv` | race | 16 |
| `laps.csv` | clean race lap | 8,018 |
| `teams.csv` | team | 11 |
| `forecasts.csv` | race forecast published by the live pipeline | 4 |

**races.csv**: `straight_m` length of the longest full-throttle straight measured; `clean_laps`,
`drivers`; `clip_share` share of clean laps that clip; `drop_kmh_median` median full-throttle
speed loss; `clipped` (clip share at least 0.5); `model_drop_kmh` and `model_call` the physics
model's prediction from the qualifying lap (clip if 3 km/h or more), `call_right`;
`race_recharge_mj`, `quali_recharge_mj` the FIA's maximum recharge per lap for the race (Overtake
not active) and for qualifying, from the FIA's Power Unit Information document for the event;
`wet_race` (Bahrain, held at Sepang, ran from wet to dry).

**laps.csv**: `driver` (three-letter code), `team` and `team_name` (Jolpica constructor at that race),
`maker` (power unit maker), `lap`, `lap_time_s`, `top_speed_kmh` and `end_speed_kmh` on the straight,
`flat_out_drop_kmh` (speed lost while still at full throttle), `clips` (drop of 3 km/h or more).

**teams.csv**: `excess` a team's share of clipping laps minus the field's at the same race, averaged
over races, with a 95% interval (`lo`, `hi`) from resampling races.

**forecasts.csv**: each call made by the race-week pipeline, with the measured outcome; `note`
says when a call was made after the race but before its data was opened (Mexico City), or why a
race was not judged (Qatar).

## How it was made

Speed, throttle and lap data come from OpenF1 (Formula 1 live timing), driver teams from Jolpica
race results, energy limits from FIA documents (read at the source; checked again on
2 December 2026). A lap is kept only if it is not lap 1, is within 7% of the race's median lap
time (which removes safety-car and slowed laps), has no pit stop, has full-throttle data on the straight, and
has no frozen speed channel. Code: `scripts/multi_race.py` (laps),
`scripts/team_map.py` and `scripts/pu_clipping.py` (teams), `scripts/export_dataset.py` (this
dataset), in the ERS-Lens repository. Every prediction was stated before its test;
the research log records them, two of the earliest only afterwards, including those that failed.

## Known limits

- One straight per circuit, the longest; clipping elsewhere on the lap is not measured.
- The measurement cannot tell super-clipping (harvesting at full throttle) from deployment that
  fades; both show as speed lost at full throttle.
- Hungary was measured on a stretch cut short at the lap's start line (455 m); measured on the whole
  straight its clip share is 0.028 instead of 0.014. Values here are as published.
- Bahrain ran from wet to dry; its clip share rose through the race as the track dried.
- Wet laps are not separated beyond the 7% pace check.

## Licence and citation

Data: CC BY-NC-SA 4.0 (non-commercial, share-alike), as required by the OpenF1 and Jolpica data it is
derived from. Code: MIT. Not affiliated with Formula 1, the FIA, any team, OpenF1 or Jolpica.
Cite the repository's Zenodo record: https://doi.org/10.5281/zenodo.24238737
