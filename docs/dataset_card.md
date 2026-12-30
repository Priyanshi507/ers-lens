# ERS-Lens 2026: Formula 1 battery clipping, measured lap by lap

How much speed each 2026 Formula 1 car lost at full throttle on the longest straight, lap by lap, in 19 of
the season's 23 races (9,527 clean laps), with each car's team and power unit maker. For the first 16 of
them it also holds the FIA's energy limits and a physics model's call, and for the last races the forecasts,
each made before that race's data was opened.

In 2026 the car's battery state is not in the public timing feed. A car that runs out of electric energy on
a straight keeps full throttle but stops gaining speed, or loses it ("clipping"); that speed loss can be
measured from public speed and throttle data. This dataset is that measurement.

## Files

| File | One row per | Rows |
| --- | --- | --- |
| `races.csv` | race | 16 |
| `laps.csv` | clean race lap of those 16 races | 8,018 |
| `late_laps.csv` | clean race lap of Mexico City, Las Vegas and Abu Dhabi | 1,509 |
| `teams.csv` | team | 11 |
| `forecasts.csv` | race forecast published by the live pipeline | 4 |

**races.csv**: `straight_m` length of the longest full-throttle straight measured; `clean_laps`, `drivers`;
`clip_share` share of clean laps that clip; `drop_kmh_median` median full-throttle speed loss; `clipped`
(clip share at least 0.5); `model_drop_kmh` and `model_call` the physics model's result from the qualifying
lap (clip if 3 km/h or more), calculated after these races were run, so it is a test of the model and not a
forecast; `call_right` (13 of 16); `race_recharge_mj`, `quali_recharge_mj` the FIA's maximum recharge per
lap for the race (Overtake not active) and for qualifying, from the FIA's Power Unit Information document
for the event; `wet_race` (Bahrain, held at Sepang, ran from wet to dry).

**laps.csv**: `driver` (three-letter code), `team` and `team_name` (Jolpica constructor at that race),
`maker` (power unit maker), `lap`, `lap_time_s` (corner to corner, see below, so not the official lap time),
`top_speed_kmh` and `end_speed_kmh` on the straight, `flat_out_drop_kmh` (speed lost while still at full
throttle), `clips` (drop of 3 km/h or more).

**late_laps.csv**: the same columns and the same measurement for the three races that were forecast and then
judged. They are kept apart because `races.csv` and `teams.csv` are computed from the first 16 races only.
Straights measured: Mexico City 1,245 m, Las Vegas 1,675 m, Abu Dhabi 990 m.

**teams.csv**: `excess` a team's share of clipping laps minus the field's at the same race, averaged over
the 16 races, with a 95% interval (`lo`, `hi`) from resampling races.

**forecasts.csv**: each call made by the race-week pipeline, with the measured outcome; `note` says when a
call was made after the race but before its data was opened (Mexico City), or why a race was not judged
(Qatar).

## How it was made

Speed, throttle and lap data come from OpenF1 (Formula 1 live timing), driver teams from Jolpica race
results, energy limits from FIA documents (read at the source; checked again on 2 December 2026). Each lap
is re-cut at the circuit's slowest corner, so that a straight crossing the start line is measured whole: a
row runs from that corner in the lap named to the same corner in the next lap. A lap is kept only if it is
not lap 1, is not more than 7% slower than that driver's median lap (which removes safety-car and slowed
laps), touches no pit stop, has full-throttle data on the straight, and has no frozen speed channel. Code:
`scripts/multi_race.py` (laps), `scripts/team_map.py` and `scripts/pu_clipping.py` (teams),
`scripts/export_dataset.py` (this dataset), in the [ERS-Lens
repository](https://github.com/Priyanshi507/ers-lens). Its research log records every prediction with its
result, including those that failed; two of the earliest were written down only after their test.

**Races not in the lap files.** Australia: OpenF1's lap table is incomplete. Britain: 18 clean laps, below
the floor of 20. São Paulo: wet qualifying, so the model's track would not have been a dry car's; it was
left out before its data was opened. Qatar: the reference lap split the main straight at the start line, so
the call was made on the wrong stretch and the race was closed without a judgement.

## Known limits

- One straight per circuit, the longest; clipping elsewhere on the lap is not measured.
- The measurement cannot tell super-clipping (harvesting at full throttle) from deployment that fades; both
  show as speed lost at full throttle.
- Hungary was measured on a stretch cut short at the lap's start line (455 m); measured on the whole
  straight its clip share is 0.028 instead of 0.014. Values here are as published.
- Bahrain ran from wet to dry; its clip share rose through the race as the track dried.
- The model's speed loss is a rough size, not a measurement: it is larger than the real median in 8 of the
  11 races of `races.csv` that clipped (the Dutch Grand Prix 28 km/h against 4). Use the measured columns
  for the real cars.
- Every model value here was solved before 24 December 2026, without the FIA's rule on how fast electric
  power may be cut (C5.12.6 and C5.12.7).
- Japan's `model_drop_kmh` (28.7) was solved on a track 7% too short. On the rebuilt track it is 42.1,
  against 46.0 measured; the call is the same.
- Hungary's 71 clean laps are all from laps 2 to 6, because the speed feed stalls after that.
- `lap_time_s` is too short to be a whole lap on 22 rows (more than 7% under the race's median: Mexico City
  15, Dutch 5, China 1, Monaco 1). They are kept because the published shares include them; without them no
  race's clip share moves by more than 0.001 and no median changes.
- Wet laps are not separated beyond the 7% pace check.

## Licence and citation

Data: CC BY-NC-SA 4.0 (non-commercial, share-alike), as required by the OpenF1 and Jolpica data it is
derived from. Code: MIT. Not affiliated with Formula 1, the FIA, any team, OpenF1 or Jolpica. Cite the
repository's Zenodo record: https://doi.org/10.5281/zenodo.24238737
