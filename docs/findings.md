# ERS-Lens: all findings

This is the full record: every finding with its table, limits and commands. The [front page](../README.md) is the short version. The dated
log of every decision and prediction is [research_log.md](research_log.md).

**What public telemetry can and cannot reveal about 2026 Formula 1 energy management.**

The 2026 regulations split power roughly equally between a ~400 kW combustion engine and a
350 kW electric motor (MGU-K), so battery deployment decides races. But battery charge,
deployment and harvesting are absent from the public timing feed
([FastF1 discussion #861](https://github.com/theOehrly/Fast-F1/discussions/861)).
ERS-Lens works out what an outsider can still learn from speed, throttle and brake data,
and measures it across the 2026 season.

> Status: active research. Every hypothesis is recorded in
> [`docs/research_log.md`](research_log.md), including the ones that failed.

**Newest: real twins (30 December 2026).** The claim that speed hides a hybrid's battery was shown on simulated cars only. It has now been tested on 20 real road cars, with the pairs and the
predictions public before their battery data was opened. On battery alone speed explains 0.91 of what the battery does; once the engine is used, 0.13 (finding 16).

**A map solved again (December 2026).** Suppose a rival's car were known exactly: where, on 20 circuits, could its
battery charge still be seen in the speed trace? The first map came from a solver that ignored one FIA rule. Solved again
under the rules as written, it did not hold: none of four predictions passed, and 7 of 20 circuits failed the solver's own
accuracy checks. Two statements that stood here are withdrawn, that 2.5 MJ and 3 MJ look nearly the same at 12 of the 20 circuits and
that a nearly empty battery shows at every one. The solver has since been corrected and all 20 circuits
are solved. Four new predictions for that map failed too, three of them because laps were still missing when it was judged. On the complete map a battery below 1.5 MJ shows at every circuit, which was
seen and not predicted (finding 14).

**In short.** Battery state cannot be read from public telemetry (finding 1), but the speed a car
loses at full throttle can, and in 2026 races it is lost mostly on long straights (finding 3). From
Miami the FIA raised the super-clipping limit from 250 to 350 kW, a change argued for as a way to
replace lift-and-coast. Solving each circuit under both rules with a lap-time-optimal solver, the change
moves harvesting from lift-and-coast into super-clipping at 17 of 17 circuits that use it (finding 13).
Real 2026 race laps, measured the same way, barely lift and coast at all (9.3% of laps, for about a second): on long straights they lose
speed at full throttle instead, which is what super-clipping looks like from outside, though public
data cannot separate it from deployment fading. Every prediction was stated before its test; those that failed are reported with
those that held, and a forecast for 2027 is dated before any 2027 race (finding 12).

## Key findings

### 1. A car's battery state cannot be recovered from speed telemetry

On a full-throttle straight, a car with different engine power, different drag and a
different electric deployment can produce exactly the same speed trace. Electric power is identifiable
from speed only up to an unknown function of speed, so battery energy is not identifiable.

![Two regulation-legal cars with identical speed and different hidden electric power](identifiability.png)

Searching a grid of engine power and drag values for regulation-legal alternatives
(deployment within the speed-dependent MGU-K cap at every instant) with identical
telemetry, battery energy used on one straight spans:

| ICE power known to within | Drag area known to within | Battery energy spread | Share of 4 MJ window |
| --- | --- | --- | --- |
| ±10% | ±20% | 2.53 MJ | 63% |
| ±5% | ±10% | 1.65 MJ | 41% |
| ±2% | ±5% | 0.76 MJ | 19% |

Reproduce: `python scripts/identifiability_demo.py` (rows 2 and 3: `--max-ice-change 0.05
--max-cda-change 0.10` and `0.02 0.05`; checked against this table by `tests/test_readme_claims.py`)

This is shown on simulated cars; finding 16 tests the same claim on real hybrids. It is for an unknown car. Finding 14 asks the opposite question: with the car known, where on the calendar
would its battery charge show in the speed trace at all?

### 2. The drop in electric power during clipping *can* be measured

On a clipping lap the car passes each speed twice at full throttle: accelerating before the
speed peak and decelerating after it. At equal speed, drag, rolling resistance and engine
power cancel, leaving only the change in electric power:

```
ΔP_e = (ΔKE + m·g·Δz_up) / T_up + (ΔKE − m·g·Δz_down) / T_down,   ΔKE = ½·m·(v_hi² − v_lo²)
```

It needs only the car's mass and the circuit's elevation profile, never drag or engine
power, so it returns the same answer for every car in finding 1. On 40 simulated cars
with 4 Hz sampling, whole-km/h rounding and noise: correlation **0.98** with the true
power drop, mean error **19.6 kW** on a 265 kW mean (bias -5%), no false detections, and
62% of clipping laps measurable. A 5% error in the assumed mass shifts estimates by about 5%.
Reproduce: `python scripts/energy_validate.py` (checked against this text by
`tests/test_readme_claims.py`).

### 3. Clipping is common on long straights, not on every circuit

| Race (2026) | Period | Clean laps | Laps clipping ≥3 km/h | Clipping time | Median power drop |
| --- | --- | --- | --- | --- | --- |
| Australia | before | 227 | 97% | 4.9 s | 187 kW |
| China | before | 255 | 93% | 5.6 s | 179 kW |
| Japan | before | 50 | 86% | 3.2 s | 185 kW |
| Miami | after | 494 | 96% | 6.0 s | 177 kW |
| Canada | after | 655 | 98% | 4.7 s | 206 kW |
| Austria | after | 959 | 82% | 1.9 s | 279 kW |
| Belgium | after | 284 | 96% | 7.0 s | 125 kW |

Measured on each circuit's longest interior straight. Normalised by straight length, cars
spent 34.7% of the straight losing speed at full throttle before the FIA's Miami changes and
34.1% after (exact permutation test with races as the unit, one-sided p = 0.51).

![Clipping before and after the Miami rule changes](multi_race_R.png)

**Out-of-sample test: the seven-race result does not hold across the calendar.** Why those
seven races were chosen was never recorded, so the finding was re-tested on the 11 other 2026
races held so far, with predictions logged before any of their data was loaded (research log,
2026-10-30). Prediction E1 (at least 80% of clean laps clip at every new race) **failed**: it
held at 2 of 8 measurable races.

| Race (2026) | Measured straight | Clean laps | Laps clipping ≥3 km/h | Clipping time |
| --- | --- | --- | --- | --- |
| United States | 975 m | 700 | 93% | 3.5 s |
| Spain (Madrid) | 865 m | 636 | 92% | 1.9 s |
| Italy | 1240 m | 539 | 54% | 0.8 s |
| Bahrain | 700 m | 510 | 23% | 0.5 s |
| Barcelona | 415 m | 633 | 5% | 0.0 s |
| Monaco | 510 m | 960 | 4% | 0.0 s |
| Azerbaijan | 680 m | 582 | 1% | 0.0 s |
| Singapore | 590 m | 271 | 0% | 0.0 s |

Britain (18), the Netherlands (4) and Hungary (0 clean laps) had too few laps to measure.
The before/after comparison over the 14 measurable races (E2) is still not significant (one-sided
p = 0.12; 0.06 with Australia, which OpenF1 does not hold in full, added from FastF1), but it is no
longer informative: every race with almost no clipping comes after Miami, so circuit
and rule period cannot be separated. Clipping rises with the length
of the measured straight (Spearman 0.83 over 14 races).

**Whole straights: part of that failure was the measurement.** The method skipped any straight
crossing the start/finish line, because lap distance resets there. Re-cutting every lap at the
middle of the slowest corner measures those straights whole (`multi_race.py --rebase`), with
predictions logged first (research log, 2026-11-01):

| Race (2026) | Straight measured before / now | Laps clipping ≥3 km/h before / now |
| --- | --- | --- |
| Azerbaijan | 680 / 1,980 m | 1% / 97% |
| Japan | 730 / 2,030 m | 85% / 96% |
| Barcelona | 415 / 1,005 m | 5% / 39% |

Every straight that grew by 200 m or more shows more clipping (R1 held, 3 of 3), and straight
length still explains clipping (Spearman 0.80 over 16 races, R3 held). But most of the other
new races still clip on fewer than 80% of laps (R2 failed, 3 of 10): Monaco, Singapore and
Hungary show almost none on straights measured whole. Clipping is real wherever a straight is
long, and genuinely rare where none is.

### 4. Most 2026 public telemetry needs cleaning first

Physical plausibility checks (sample gaps, frozen or stale speed, braking into the corner,
flat-out run length) kept **2,924 of 6,400** candidate race laps. Without them, Shanghai
data suggested Gasly clipped on 24% of 45 laps against 94% of 48 for teammate Colapinto in the
same car. The checks reject all but one of Gasly's laps and keep 19 of Colapinto's, so that
difference rested on laps that fail them, and the two cannot be compared at that race.

### 5. Neural networks trained in simulation can be confidently wrong

The identifiability result predicts a failure mode for machine learning: a network trained
on simulated laps where every car is identical can learn battery energy through the
simulator's fixed car parameters, not the physics. Predictions were committed to the
research log before any training run. Results are means over 5 random seeds.

![Prediction error across seeds, and the effect of more data and capacity](ml_robustness.png)

| Training and test data | RMSE (MJ) | 90% intervals containing the truth |
| --- | --- | --- |
| Identical cars | 0.007–0.014 | 88–89% |
| Varied cars (ICE ±10%, drag ±20%) | 0.155–0.352 | 87–90% |
| **Trained on identical cars, tested on varied cars** | **0.633 ± 0.005** | **3%** |

Trained on identical cars, the network claims ±0.014 MJ certainty while its real error is
0.633 MJ: about 45 times overconfident, in every seed. Trained across realistic car
variation, it reports honest uncertainty instead (about ±0.30 MJ predicted against
0.35 MJ actual error). With 4× more data and a larger network, varied-car error falls only
10% (0.349 → 0.313 MJ) and stays 28 times the identical-car error; the network resolves
about half of the car-parameter ambiguity at every scale. Near-perfect accuracy on
simulated races is therefore weak evidence for real-race performance unless the simulator
varies the car.

Of nine pre-registered predictions, two did not hold: restricting strategies to a simple
family did not make battery energy learnable, and identical-car error fell 21% with more
data and capacity, not the predicted 30%. A training bug that silently returned untrained
weights after divergence was found from one anomalous error bar, fixed, and every
experiment re-run; details in the research log.
Reproduce: `python scripts/ml_identifiability.py` and `python scripts/ml_robustness.py`

### 6. Lap time lost to clipping

For strategists, the useful unit is seconds. For each lap, ERS-Lens simulates the same car
keeping its pre-clip power until the braking point, across every plausible combination of
engine power, drag and mass that fits the observed acceleration, and reports the time
difference.

![Time lost to clipping per lap at the four reported circuits](laptime.png)

| Circuit (2026) | Median time lost per lap | Interquartile range |
| --- | --- | --- |
| Australia | 0.13 s | 0.08–0.21 s |
| China | 0.33 s | 0.20–0.46 s |
| Miami | 0.28 s | 0.18–0.50 s |
| Canada | 0.25 s | 0.16–0.34 s |

Accuracy is about ±0.06 s per lap, measured on simulated laps that deliberately break the
method's assumptions (constant pre-clip power, gradual clipping, uphill road); the method
tends to overestimate when its deployment-shape assumption is wrong. On real laps, time
lost tracks the detector's clipping duration (Spearman 0.77–0.88 at three circuits, 0.54
in Australia). The method refuses to report circuits it cannot measure honestly: Austria
(only 30% of laps have enough running before the speed peak), Spa (61% of laps
physically implausible) and Japan (too few laps). Team comparisons are exploratory and not
claimed.

Out of sample (prediction E3, logged before the data was loaded), the 0.05–0.50 s range
**failed**: of the seven new circuits that pass the reporting rule, only the United States
(0.06 s) is inside it; Spain is 0.04 s and Monaco, Barcelona, Azerbaijan, Bahrain and Singapore
0.00 s. Italy is not reported (24% of laps physically implausible). Time lost to clipping is
material only where the measured straight is long.
Reproduce: `python scripts/laptime_real.py --events Australia China Japan Miami Canada Austria Belgium`

### 7. Hypotheses tested

Of the twelve hypotheses below, only one held as first tested, and it is not informative.
All were stated before their tests; ten were also recorded in the research log beforehand.

| Hypothesis | Result |
| --- | --- |
| Clipping share falls after the Miami changes | Not supported (34.7% vs 34.1%, one-sided p = 0.51) |
| Harvest power after clipping rises after Miami | Not supported |
| Elevation correction moves Austria and Spa towards flat circuits | Not supported |
| Deployment before clipping rose after Miami (held-out test: every later race ≥ 0.45) | Not confirmed (Italy 0.40) |
| Ramp-limited clipping fits better on ≥5 of 7 circuits | Not supported (1 of 7) |
| Regulation taper formula improves agreement between estimators | Not supported (0.55 → 0.54) |
| Median time lost per lap at every measurable circuit is 0.05–0.50 s | Not held on first run (Austria, Spa failed); after fixes, met at the four reported circuits |
| Time lost tracks the electric power drop (Spearman ≥ 0.4) | Not held (0.30); the check ignored clipping duration, against which Spearman is 0.54–0.88 |
| Parameter ambiguity in time lost is under 10% | Not held (15.7% on the first run, about 17% after the fixes) |
| E1: at least 80% of clean laps clip at every new race (11 races, out of sample) | Not held (2 of 8 measurable races) |
| E2: still no before/after Miami difference with all races | Held (one-sided p = 0.12), but confounded by circuit |
| E3: median time lost 0.05–0.50 s at every new reported circuit | Not held (1 of 7) |

### 8. Strategy Lab: the lap-time-optimal strategy clips

What is the fastest way to spend and recover electric energy on a 2026 lap, and does it clip?
Dynamic programming over battery state of charge finds the optimum for one charge-neutral lap
under the 2026 energy rules (MGU-K cap and speed taper, 4 MJ window, per-lap recharge limit).
Every result is checked: the optimizer's predicted lap time must match a replay in the lap
simulator to within 0.05 s, and the lap must end with the charge it started with, or the result
is not used. Seven predictions were recorded on
2026-10-05, before any code.

The model car could not be calibrated to one drag and engine-power value: the four pole laps
prefer different points on a ridge of equally good fits. So every prediction was tested on
three cars (the original car and both ends of that ridge), and a verdict counts only if it is
the same for all three.

| Prediction | Result on the three cars |
| --- | --- |
| S1: the optimum clips on the longest straight (power at the speed peak ≤ 50% of its earlier mean) | **Held** on all three with the car-file limit; with the per-race 2026 limits on one of three (Australia: low-drag end 0.58, high-drag end 0.70) |
| S3: it still clips with the MGU-K speed taper removed, at ≥ 3 of 4 circuits | Held on two of three with the car-file limit (original car 2 of 4: Australia and Miami 0.51, against 0.50); with the per-race limits on two of three |
| S2: the optimum clips for ≥ 80% of 27 legal cars at every circuit | Depends on the car: holds for the original car and the low-drag end, fails at the high-drag end (Australia 67%) |
| S4: energy is deployed ≥ 20 km/h below the mean full-throttle speed | Depends on the car: 16-24 km/h at the high-drag end |
| S5: the optimum is within 0.3 s of the best tuned simple rule | **Not held**: the optimum is 1.8-3.7 s faster |
| S6: gradient descent through the JAX simulator matches the DP optimum | **Not held**: it stalls in local optima |
| S7: the optimal speed-peak position lies in the range seen on real laps | **Not held** (0 of 4 circuits, every car) |

These are the certified results (2026-11-14; results/strategy_*_c): ten bisection steps, and 535
of 538 DP solves across findings 8, 9 and 11 are proven within 0.01 s of the best lap on the
model's own grid (the grid itself can cost more; see Limitations). Against the previous runs three verdicts here changed (S2 and S1 with per-race limits for
the low-drag end, S3 with per-race limits for the high-drag end), and each change is a switch
between two strategies whose lap times differ by less than 0.01 s, one clipping at the speed peak
and one not. The proven gap bounds lap time, not the strategy: where the optimum is this flat,
whether it clips at one circuit is not determined by the model, so S1-S3 are read as counts
across circuits and cars, not as single-solve facts (research log, 2026-11-14).

The optimum clips at the end of the longest straight on every car with the car-file limit, and
with the taper removed it still clips on two of the three cars: near top speed, drag absorbs
power roughly as v³, so a joule deployed there buys little time. Clipping is therefore partly
the optimizer's choice and not only a side effect of the taper, but that conclusion holds for
some cars and limits, not all. The optimum is bang-bang on every car (95-99% of full-throttle
points of the nominal laps at the MGU-K cap or at zero). Compared with real race laps, lined up at the braking point,
the original car's optimum peaks too late at every circuit, while each calibrated car lands
inside the middle half of real laps at two of four circuits (exploratory: the battery is not
observable). The car calibration failed its own acceptance test, so modelled lap
times carry about ±0.7 s per lap of between-circuit uncertainty, and the pole laps are assumed
to be close to energy-optimal.
Against real 2026 races (predictions Y1-Y2, written before the comparison), with the optimum's
speed loss measured as the real laps' is, from the peak of the longest straight to the end of full
throttle: the model clips where real cars clip at 13 of 16 races (Y2 held; it clips at Barcelona,
Bahrain and Hungary, where fewer than half of real laps do), but it does not rank circuits as real
cars do (Spearman 0.58, Y1 not held). Its size matches real cars at China, Japan, Miami, Spain and
the United States (0.6-1.4 times) and is 1.9-7 times too large at Canada, Azerbaijan, Belgium,
Italy, Austria and the Netherlands (`scripts/hindcast_2026.py`). A first version of this comparison
measured the model to the end of the straight, braking included, and reported Spearman 0.79 and 11 of
16; the correction is in the research log (2026-11-14). Japan was solved on a track later found 7% short;
on the rebuilt one the model loses 42.1 km/h against 46.0 in real laps (it was 28.7), which would make the ranking 0.66;
the recorded verdict stands (see Limitations). The 13 of 16 does not hinge on the two
cut-offs: re-judged at 20 pairs of threshold (2-5 km/h) and race cut (0.3-0.7 of laps), the call
gets 10 to 15 right and beats the majority call at every pair (`scripts/robustness.py`). So the model is used for the direction in
which a rule moves super-clipping, not for how much a real car clips or how circuits rank.
Out of sample (protocol and race limits fixed before any data, research log 2026-11-14): at Mexico
City the model, solved from the qualifying track before the race data was opened, said no clipping
(0.86 km/h); real cars clipped on 18% of 625 clean laps, median 1.0 km/h. At Las Vegas, predicted
before the race, it said clip (24.1 km/h); real cars clipped on 90% of 194 clean laps, median
12.0 km/h. O1 needed 2 of 3 races and holds at 2 of 2; the size is again about twice too large.
Qatar was called automatically before its race (clip, 19.9 km/h) and is not judged: its reference lap
split the main straight at the line, so the call was made on the wrong stretch, where the lap checks
kept 2 of 945 race laps (since fixed; research log 2026-11-30). Abu Dhabi, the first race called with a
probability, was called to clip (92%, drop 12 km/h, 80% range 2.0-24.4) and did: 88% of 690 clean laps,
median 7.0 km/h. That makes 3 of 3 judged calls right, too few to say how good the calls are.

Is the size error a race effect? The model's track and car are a qualifying lap's, but its lap must
end at the charge it started with, as in a race. A qualifying push lap solved as driven (qualifying
recharge limit, full battery at the start, free at the end; `fia_fix.py --push-lap`) was compared
with real qualifying laps at the 11 races with enough of them (predictions QL1-QL4, written first):
it does not rank circuits better (Spearman 0.45; a charge-neutral control 0.60) and is still 1.9
times too large where real laps clip, so the size error is not the session's. Air density by circuit
(D1-D4) and the two calibrated cars (S1-S4) do not explain it either (research log, 2026-11-18;
`docs/experiment_index.md`).
The direction is right: where real qualifying and race laps differ, the model moves the same way at
6 of 7 races (QL4 held; `scripts/quali_test.py`).
Explore every optimal lap on the [Strategy Lab page](https://priyanshi507.github.io/ers-lens/strategy.html).
Full record: [`docs/research_log.md`](research_log.md), entries from 2026-10-05.
Reproduce: `scripts/kaggle_rerun_certified.md` (free Kaggle T4 x2), or `python scripts/strategy_run.py --tracks
results/tracks --car configs/car_2026_q_low.yaml --out results/strategy_q_low_c`, then `--rules` and
`--refine`, then `python scripts/strategy_evaluate.py --runs results/strategy_q_low_c/runs.csv`

**Corners at race speed, 25 December 2026: closer, and not adopted.** The model's corner speeds come from a qualifying lap, and real race laps take the same corners
at 0.86 to 0.99 of them. Three inputs were changed, none fitted to the speed loss: corner speeds and the push out of corners, both measured from race laps, and the
engine may charge the battery while the car slows for a corner, as Formula 1's rule guide describes. Five marks were fixed before 14 races were solved:

| Prediction | Needed | Result |
| --- | --- | --- |
| RP1: laps passing the solver's checks | 13 of 14 | 14, held |
| RP2: median model / real loss where cars clip | 0.67-1.5 | 0.82, held (2.07 with qualifying corners) |
| RP3: mean size error against qualifying corners | at most 0.6 | 0.67, **not held** |
| RP4: clip or not called right | 12, and no fewer than before (13) | 12, **not held** |
| RP5: Spearman with the real losses | 0.6 | 0.62, held |

RP2 to RP4 all had to hold for the new inputs to be used, so the results above keep the old ones. Six circuits that were 12-27 km/h too large come within 4.1 km/h, but Japan, the
season's heaviest clipping, falls to 6.7 against a real 46 km/h.

**Under every FIA rule in the model, 25 December 2026.** The laps above cut electrical power faster than the rules allow. Solved again with that limit and a corrected solver, the call is right
at 12 of 16 races (13 needed, **not held**): the same three wrong calls, and no lap found at the Netherlands. The ranking is 0.70 over 15 races (0.6 needed, held). Where real cars clip, the model's
speed loss is still a median 1.56 times the real one (research log, 2026-12-25; `scripts/legal_calendar.py`). The Dutch lap has been found since: 13 of 16, for information, with 33 km/h lost against a real 4.

**What real cars do in slow corners, 25 December 2026 (exploratory).** Formula 1's broadcast showed two cars' battery percentage at China, lap 27. Lined up with their telemetry, Leclerc
gained 1.32 MJ and Hamilton 1.04 MJ from turn 2 to just before turn 4, at 80-172 km/h, where braking could have given at most 0.18 MJ. So most of it came from the engine, at 173-220 kW.
The model stores 0.58-0.80 MJ between the same places: it charges too little in slow corners, not too much. Two cars on one lap are not enough to set a number in the model, so none is set
(research log, 2026-12-25; `scripts/broadcast_corners.py`).

### 9. The FIA's Miami fix, solved on the same circuits

From Miami the FIA raised the power a car may harvest while flat out (super-clipping) from
250 to 350 kW. Real races cannot show the effect: each circuit raced under one rule, and every
circuit with almost no clipping came after Miami. So the Strategy Lab solves each circuit under
both caps with everything else equal. Predictions were recorded before each run (research log,
2026-11-01).

| Result under 350 kW, original car, 18 circuits | Circuits |
| --- | --- |
| Super-clipping harvests more energy (C1) | **15 of 18, held** (not Singapore or Spain; Monaco: none under either cap) |
| Less of it on the longest straight (not predicted) | 13 of 18 (not China, the Netherlands or Spain; Monaco and Singapore: none there) |
| More of it below 250 km/h (not predicted) | 15 of 18 (not Monaco, Singapore, Spain) |
| More of it below 200 km/h (C2) | 13 of 18, **not held** (not Hungary, Monaco, Singapore, Spain, United States) |
| Lap never slower by more than 0.02 s (C3) | **18 of 18, held** (United States 0.0014 s slower, inside its proven gap of 0.007 s) |

**Under every FIA rule in the model, 25 December 2026: the direction stays, the counts fall short.** These laps cut electrical power faster than the rules allow. Solved again with that limit
and a corrected solver, super-clipping stores more energy under 350 kW at 13 of 18 circuits (15 needed) and the lap is not slower at 16 of 18 (17 needed), so both marks are **not held**. Two circuits
count as misses because one of their laps was not found (the Netherlands and Barcelona). At the other 16 the 350 kW lap is never slower by more than 0.002 s, and it stores less only at China and
Singapore; at Monaco no lap super-clips (LG1-LG3, research log, 2026-12-25; `results/legal_calendar`). The two missing laps have been found since, by mending the search: more super-clipping
at 15 of 18 and never slower at 18 of 18, for information; the verdicts stay (`scripts/missed_laps.py`).

In the model, the fix does what it aimed at on the straights at most circuits, less super-clipping
at the end of the longest one, while super-clipping as a whole takes more energy, mostly at lower
speeds. On four circuits with three cars, total super-clipping time fell at all 12 pairs (by
2-19%) while its energy rose by 3.5-23% (predictions F1-F4: F2 and F3 held; F1 not held, because
the lap gain exceeded the predicted 0.20 s for two cars at Australia, 0.28 and 0.27 s; F4 not held,
3 of 4, because at China super-clipping energy steps down by 0.056 MJ from 300 to 350 kW, between
laps 0.003 s apart). This is the lap-time optimum of a
simplified car, not a measurement of real cars. Every circuit uses its recharge limit from the
FIA's per-race Power Unit Information document
([`configs/rules_2026_races.yaml`](../configs/rules_2026_races.yaml)).

These results are the certified re-run (results/fia_fix_calendar_c and results/fia_fix_c,
2026-11-14): every solve is proven within 0.013 s of the best lap on the model's own grid (see Limitations). Against the
previous run only F4 changed (held to not held). The harvest correction (2026-11-13): the model had applied the MGU-K's
speed taper, which the rules apply only to propulsion (C5.2.8), to harvesting as well; it now
limits harvesting by the absolute 350 kW (C5.2.7). Against the tapered runs it changed no verdict,
but it moved the counts (C1 17 to 15, C2 14 to 13, less on the longest straight 16 to 13), so the
earlier explanation of this finding, which relied on the taper, has been withdrawn. The finer
price search also removed the one circuit (Bahrain) where 350 kW had looked slower than 250 kW
by 0.020 s. The first runs, kept unchanged, recorded
C1 held (16), C2 not held (12), C3 not held (17), F2 not held (8 of 12) and F3 held (10 of 12);
the failures there came from solves that the solver bug broke (research log, 2026-11-03).

![Super-clipping energy and time against the cap](fia_fix_dose.png)

Explore every circuit under both caps on the [FIA-fix page](https://priyanshi507.github.io/ers-lens/fia.html).

Reproduce: `scripts/kaggle_rerun_certified.md` (free Kaggle T4 x2), or `python scripts/fia_fix.py --out
results/fia_fix_c` (four circuits) and `--cars original --caps 250 350 --out
results/fia_fix_calendar_c --events ...` (every circuit), then `python scripts/fia_fix_verdicts.py
[--calendar] --runs <out>/runs.csv`.

These solves cannot lift and coast. With that option added, super-clipping still rises under 350 kW
at 17 of 18 circuits, and lift-and-coast falls at every circuit that uses it (finding 13).

### 10. Whole-race energy plans: carry a little more charge, spend it at the end

Which charge should a car carry from lap to lap over a race? A lap table (fastest lap from every
start charge to every end charge, 0-4 MJ in 0.5 MJ steps, within the recharge limit, every lap a
simulator replay) feeds a race-level plan. Prior work on race allocation for the 2014-2025 power
unit: Duhr et al., *IEEE Transactions on Vehicular Technology* 72(6), 2023. Before the plans are
judged, every same-charge lap in the table must be within 0.05 s of an independent single-lap
solve; this failed twice (price search too coarse, research log 2026-11-02 and 2026-11-13) and
passes on the corrected tables (largest difference 0.006 s).

| Prediction (2026-11-02), original car, 4 circuits | Result |
| --- | --- |
| W1: the best plan is within 0.1 s of a simple plan (hold 2 MJ, spend on the last lap) | **Not held**, 2 of 4 (Australia 0.45 s, Canada 1.42 s better) |
| W2: the best plan gains 0.1-1.0 s over holding 2 MJ all race | **Not held**, 3 of 4 (Canada 1.88 s) |
| W3: the best plan ends the race at 0 MJ | **Not held**, 3 of 4 (Miami ends at 0.5 MJ) |

Found afterwards: a charge-neutral lap is fastest on a plateau from about 2.5 to 3.5 MJ and slower
at both ends (too little charge runs the battery short within the lap; a full battery leaves no
room to harvest). At Australia and Canada 2 MJ is below the plateau, so the best plan builds
0.5 MJ on lap 1, holds it and spends it on the last lap; at China and Miami 2 MJ is already on it.
The per-lap differences are small (0.008 s at Australia, 0.023 s at Canada) and are confirmed by
single-lap solves whose proven optimality gap is at most 0.003 s; over 58-68 laps they add up.
results/race_h2; research log, 2026-11-13.
Reproduce: `scripts/kaggle_race_refined.md` (free Kaggle T4 x2), then `python scripts/race_plan.py plans
--out results/race_h2` (reads race lengths from the Jolpica API).

### 11. The FIA's real 250 kW sectors

From Miami, in race sectors that each event's FIA document names, MGU-K deployment is limited to
250 kW below 310 km/h (Section C, Issue 21, C5.2.8 iii; Section B, Issue 09, B7.2.1 b xii). The
Strategy Lab now applies each race's own sectors (14 circuits, read from the FIA PDFs;
[`configs/deploy_sectors_2026.yaml`](../configs/deploy_sectors_2026.yaml)) and compares them with no
sector limit and with 250 kW on the whole lap, the bound used before.

| Original car, 14 circuits | Result |
| --- | --- |
| P1: no limit <= FIA sectors <= 250 kW everywhere | **14 of 14, held** |
| P2: the sectors cost at most half of 250 kW everywhere | **14 of 14, held** |
| P3: the optimum deploys less inside the sectors and more outside | **14 of 14, held** |

The real sectors cost 0.007-0.229 s per lap (Italy least, Spain most, where they cover 66% of the
lap), against 0.25-0.57 s for 250 kW everywhere: summed over the 14 circuits, the old bound
overstated the rule's cost 5.7 times. The rule applies "during any power limited period", defined in an FIA document
that is not public, so these numbers are the most the sectors can cost; the true cost lies
between zero and them. Predictions were written before the run (research log, 2026-11-03). The
first run, with the solver bug, recorded P1-P3 not held; its two impossible laps (an extra
limit giving a faster lap) are what exposed the bug. These numbers are the certified re-run
(results/sectors_c, 2026-11-14; every solve within 0.007 s of the best lap on the model); the
harvest correction changed P3 from 13 to 14 of 14 and the certified re-run changed no verdict.
Reproduce: `scripts/kaggle_rerun_certified.md`, or `python scripts/sectors_run.py --out results/sectors_c`,
then the same with `--verdicts`.

### 12. A dated forecast for 2027

The 2027 power unit rules are ratified (FIA Section C Issue 04): engine power up about 20 kW, MGU-K
deployment 300 kW without Overtake, harvesting 375 kW, a 4.5 MJ battery window. The speed curves
that limit deployment (FIA-F1-DOC-111) are not public, so every circuit is solved for a family of
four curves and two super-clipping limits, and a circuit gets a forecast only where all eight
agree. The design, three predictions and the forecast rule were written before any 2027 solve
(research log, 2026-11-13); every one of the 144 solves is within 0.0073 s of the best lap on the
model.

| Prediction, 18 circuits | Result |
| --- | --- |
| G1: the 2027 lap is faster (300 km/h curve, 375 kW) at ≥ 16 circuits | **Held**, 16 of 18 (up to 0.62 s; Monaco and Hungary slower) |
| G2: less speed lost at full throttle on the longest straight at ≥ 80% of circuits, under every curve | **Not held**: 14-17 of 18; 14 with no speed curve and 350 kW |
| G3: ≥ 95% of solves proven within 0.01 s | **Held**, 144 of 144 |

Where the answer is the same under all eight solves, the forecast is **less** full-throttle speed
loss on the longest straight in 2027 than in 2026 at 14 circuits: Australia, China, Japan, Miami,
Canada, Barcelona, Spain, Hungary, Britain, Belgium, the Netherlands, Italy, Azerbaijan and the
United States. Japan was solved on a track later found 7% short; solved again on the rebuilt one it is still
"less" under all eight. No direction is forecast at Austria, Bahrain, Singapore and Monaco, and no circuit is
forecast to lose more. The ranking of circuits is not forecast: the rule written with the hindcast
allows directions only once Y1 fails. A first version of this forecast measured speed loss with
braking included (6 less, 1 more); the correction was made before the forecast was frozen. It is to
be checked against 2027 races with the same detector (prediction F-a in the research log; F-b, on the
ranking, is withdrawn). Table: [`results/forecast_2027.csv`](../results/forecast_2027.csv).
Frozen on 15 November 2026 in three independent places: git tag `forecast-2027-v1`, archived by
Zenodo as [10.5281/zenodo.24238738](https://doi.org/10.5281/zenodo.24238738), and a public OSF
registration, [osf.io/fh6mx](https://osf.io/fh6mx), which records the file's SHA-256
(`73961e97…310f`; `tests/test_forecast_2027.py` fails if the file changes).
Reproduce: `scripts/kaggle_rerun_certified.md`, then `python scripts/forecast_2027.py --forecast --out
results/forecast_2027_a results/forecast_2027_b --baseline results/fia_fix_calendar_c`.

### 13. What the Miami change traded: lift-and-coast for super-clipping

The optimum above could harvest only by super-clipping at full throttle or on the braking curve.
Real 2026 cars can also lift and coast (throttle off, active aero closing, the MGU-K harvesting up
to 350 kW), and the Miami change was argued for as a way to replace that. With lift-and-coast added
as a choice (`--lift-coast`; predictions LC0-LC4 written before the run, research log 2026-11-14),
on the 18 circuits of 2026 with the original car and each race's recharge limit:

| Prediction | Verdict |
|---|---|
| LC0: with the option off, identical to the earlier solver; with it on, never slower | **Held**: GPU lap difference 0.0; laps 0.000-0.334 s faster |
| LC1: lift-and-coast under 250 kW at ≥ 6 circuits (≥ 0.05 MJ per lap) | **Held**, 17 of 18 (0.15-1.71 MJ) |
| LC2: less of it under 350 kW at ≥ 80% of those | **Held**, 17 of 17 (12-49% less, median 31%) |
| LC3: more super-clipping energy under 350 kW at ≥ 80% | **Held**, 17 of 18 |
| LC4: closer to real cars (median size ratio < 1.5 and Spearman ≥ 0.6) | **Not held**: 1.64 and 0.59 |

Summed over the 18 circuits, lift-and-coast falls from 14.5 to 9.8 MJ per lap and super-clipping
rises from 31.9 to 42.2 MJ: the change moved harvesting from coasting into super-clipping, as
intended, but on the model it did not remove lift-and-coast. The option does not bring the model
much closer to real cars (LC4), and the 2027 forecast is the same at all 18 circuits with or without
it (`results/forecast_2027_lc.csv`).

Real cars barely do it. Measured over the whole lap in real race telemetry (throttle below 20% with
no brake, into a braking zone, 60 m or more), a clean race lap lift-and-coasts on 9.3% of laps
over 17 races (3-23% at the 16 with at least 20 clean laps), for about a second when it does. On long straights real cars slow
at full throttle instead (finding 3), which is what super-clipping looks like from outside; public
data cannot tell it from deployment fading. The model's coasting therefore does not match real cars (RL1, RL2 and RL4 not held;
`scripts/lift_real.py`), and coasts shorter than about 0.7 s cannot be seen at the telemetry's ~4 Hz.

### 14. Where a battery could show: an observability map of 20 circuits

**Under correction since 24 December 2026.** The first map, below, comes from the solver that ignored the FIA's power-cut
rule. Solved again under the rules as written, with four predictions fixed first (AT1-AT4), none held:

| Prediction | Needed | Circuits that passed the solver's checks | All 20, for information |
| --- | --- | --- | --- |
| AT1: every step below 1.5 MJ is visible | 18 | 13, **not held** | 20 |
| AT2: 2.5 and 3 MJ look the same | 10 | 7, **not held** | 8 |
| AT3: a step between 1 and 3 MJ is not visible | 10 | 8, **not held** | 11 |
| AT4: the circuit is solved | 19 | 13, **not held** | |

The new solver is part of the problem: at 7 circuits some laps ended with less charge than they began with, or differed between two
grids. But AT2 fails even if every circuit is counted. So the statements that 2.5 and 3 MJ look the same at most circuits, and that
every step below 1.5 MJ is visible at every circuit, are withdrawn. The rest of this finding, the 2027 comparison included, is kept as the
record of the first solver and should not be quoted until the map is solved again.

**Second attempt under the rules, 25 December 2026: none of its predictions held either.** With the solver corrected, four new predictions were fixed first (BM1-BM4):

| Prediction | Needed | Result |
| --- | --- | --- |
| BM1: every step below 1.5 MJ is visible | 18 circuits | 13, **not held** |
| BM2: 2.5 and 3 MJ can be told apart | 11 circuits | 5, **not held** |
| BM3: the same answer as in the attempt above | 150 of 160 steps | 100, **not held** |
| BM4: the circuit is solved, all nine laps | 19 circuits | 13, **not held** |

At seven circuits the solver's search found no lap for one or two of the nine charges, and such a circuit counts as missed. At the 13 solved circuits every
step below 1.5 MJ is visible, and 2.5 and 3 MJ look the same at 8; that is information, not a pass. The seven circuits were then solved again
with a search that restarts from other prices: 17 of 20 circuits are solved that way, every step below 1.5 MJ is visible at all 17, and 2.5 and 3 MJ look the same at 10. The last four laps were missing because the solver refused a lap that ends with charge to spare, which is legal and
was the faster one; it now accepts such a lap within 0.01 s of the best. The map is complete: at all 20 circuits every step below 1.5 MJ is visible, and 2.5 and 3 MJ can be told apart at 10
(BM2 needed 11, so it would have missed on a full map too). No prediction was attached to this, so it is a description, and the four verdicts stay as they are (research log, 2026-12-25).

**The first map.** Give the solver one car and nine starting charges (0 to 4 MJ), and ask where the fastest charge-neutral laps
differ. A pair of neighbouring charges counts as visible where their speeds differ by at least 2 km/h over at
least 5% of the lap. Two predictions were written before any of the 153 new solves (research log, 2026-12-22):

| Prediction | Result |
| --- | --- |
| P1: charge shows more near empty and full than in the middle, at 16 or more of 20 circuits | **Not held** (13) |
| P2: at least one middle step (1-3 MJ) is not visible, at 10 or more circuits | **Held** (15) |

![Share of the lap where neighbouring battery levels differ, by circuit](atlas.png)

Seen afterwards, not predicted, and now withdrawn: below 1.5 MJ every step is visible at every circuit, and the blind band sits
high, with 12 of 20 circuits blind between 2.5 and 3 MJ. On this map, in 13 of the 31 blind pairs the two laps are the same
lap. (Corrected 23 December 2026: this said that half full
and three-quarters full often look the same. Measured directly, 2 MJ and 3 MJ do so at 5 of 20 circuits.)

With real lap-to-lap scatter added to these laps (15,835 pairs of consecutive 2026 race laps), a single lap
places the charge to within a median 0.29 MJ, if the car were known perfectly and driven optimally. Neither
holds for a real rival, so this is what the speed trace could give, not what an estimator achieves.

**The 2027 comparison, same first solver.** The same map was solved with the 2027 limits
(300 kW deployment, 5% more fuel flow, a 4.5 MJ window), before the season. The FIA's 2027 power curves are not
public, so each prediction had to hold at both ends of an assumed family:

| Prediction | Steepest taper | No taper | Result |
| --- | --- | --- | --- |
| B1: the blind range is wider than in 2026, at 12 or more of 20 circuits | 20 | 15 | **Held** |
| B2: every step below 1.5 MJ is still visible, at 18 or more circuits | 19 | 19 | **Held** |

![Hidden battery range by circuit, 2026 against 2027](atlas_2027.png)

In 70 of the 360 pairs the two optimal laps were identical, and in none of those did the battery reach empty or full.
Of the 290 pairs that differ, 259 did reach a limit. So the battery's limits explain most of what shows, not all of it.

Reproduce: `python scripts/atlas.py table`, `python scripts/atlas_report.py`, `python scripts/atlas_2027.py table`,
`python scripts/atlas_2027_report.py` and `python scripts/atlas_bound.py --laps <clone of TracingInsights/2026>`;
solves in `scripts/kaggle_atlas.md` and `scripts/kaggle_atlas_2027.md`

### 15. A blind test against a real battery

**Two recordings, fourteen laps.** Both are of a Tesla Model 3 Performance at Laguna Seca, from the same owner. In both, the estimate was sealed in a public commit before the battery column was opened, and nothing was changed in between.
The first, three laps, held two of its three marks; the second, eleven laps, held all four.

![Battery energy of every lap: the sealed estimate's 80% range against the car's own measurement](blind_battery_laps.png)

**First recording, October 2020.**

Formula 1 publishes no battery data beyond a percentage shown in a few broadcasts, so no result above can be checked properly against a real one. A public recording can: a Tesla Model 3 Performance at Laguna Seca, with speed and battery power side by side
([Adrian Cockcroft, Apache 2.0](https://github.com/adrianco/r-tesla-telemetry)). The method and pass marks were fixed on 23 December 2026, before any real data. The estimate, from speed, position and four published
numbers about the car, was sealed and pushed on 24 December before the battery column was opened.

| Lap | Sealed estimate, 80% interval | Measured | Error |
| --- | --- | --- | --- |
| 2 | 2.77 kWh (2.52 to 3.04) | 2.81 kWh | -1.2% |
| 3 | 3.52 kWh (3.23 to 3.82) | 3.95 kWh | -10.9% |
| 4 | 3.19 kWh (2.90 to 3.50) | 3.42 kWh | -6.7% |

| Mark | Result |
| --- | --- |
| EV1: median error at most 10% | **Held**, 6.7% |
| EV2: every lap inside its 80% interval | **Not held**, 2 of 3 |
| EV3: EV1 again at the quality of Formula 1's public feed | **Held**, 6.8% |

![Battery energy during three laps: estimate from speed against the car's own measurement](blind_battery_test.png)

**Second recording, June 2020** ([Apache 2.0](https://github.com/adrianco/rs-tesla-telemetry)), same method and same four numbers.

| Mark | Needed | Result |
| --- | --- | --- |
| EV1: median error | at most 10% | 6.3%, **held** |
| EV2: laps inside the 80% interval | 60% | 11 of 11, **held** |
| EV3: EV1 at the quality of Formula 1's public feed | at most 10% | 5.9%, **held** |
| EV4: Spearman between estimated and measured laps | 0.7 | 0.90, **held** |

| Lap | Sealed estimate, 80% interval | Measured | Error |
| --- | --- | --- | --- |
| 1 | 3.01 kWh (2.76 to 3.28) | 3.05 kWh | -1.1% |
| 2 | 2.66 kWh (2.40 to 2.93) | 2.76 kWh | -3.8% |
| 3 | 2.73 kWh (2.46 to 3.01) | 2.73 kWh | -0.3% |
| 4 | 2.74 kWh (2.47 to 3.04) | 2.70 kWh | +1.6% |
| 5 | 2.78 kWh (2.51 to 3.08) | 2.61 kWh | +6.8% |
| 6 | 2.56 kWh (2.28 to 2.85) | 2.36 kWh | +8.5% |
| 7 | 2.19 kWh (1.93 to 2.47) | 2.02 kWh | +8.6% |
| 8 | 2.39 kWh (2.13 to 2.67) | 2.23 kWh | +7.2% |
| 9 | 2.26 kWh (2.01 to 2.53) | 2.13 kWh | +6.3% |
| 10 | 2.36 kWh (2.11 to 2.64) | 2.21 kWh | +6.8% |
| 11 | 2.17 kWh (1.92 to 2.46) | 2.06 kWh | +5.7% |

The ranking is not a matter of pace: a lap's mean speed ranks the measured energy at 0.04 (without the slower first lap, 0.38 against the estimate's 0.87). The first estimates were 6.8% low in total and these are 3.8% high, so there is no fixed bias.

**What it supports, and what it does not.** One step only: when the car is known, speed gives the net battery energy of a lap to within about a tenth, and tells a cheap lap from an expensive one. It is one model of road car on one track, so it
shows that the result repeats and not that it holds for another car. The car's charge reading falls by more than its power reading adds up to, by about 14% in October and 22% in June, so the measurement is itself uncertain by more than the error reported.
When the car is not known, finding 1 stands (research log, 2026-12-24 and 2026-12-25). A public recording of a Formula Student car was examined for the same test and could not be used: no speed over the ground, no published weight.

Reproduce: `python scripts/blind_ev_public.py october <recording>`, or `june`; the same test for any other electric car is `scripts/blind_ev.py`

### 16. Real twins: the same test on real hybrid cars

Finding 1 is a statement about equations. Here it is tried on real cars with two power sources and a battery that was recorded.

![The same hybrid car on the same road at almost the same speed, twice, with different battery use; and how much of the battery speed explains, car by car](real_twins.png)

*Left and middle: the closest 2 km pair in the test in which the engine ran on one trip and not on the other (speed within 2.0 km/h rms). Right: every test car with enough pairs.*

**Data.** The [Vehicle Energy Dataset](https://github.com/gsoh/VED) (Oh, LeBlanc and Peng, University of Michigan, Apache 2.0): 24 plug-in hybrids and 3 electric cars in ordinary traffic, with position, speed, engine speed and battery current.

**Method.** A *twin* is a pair of 500 m stretches driven by one car on two trips: within 30 m all the way, speed within 5 km/h (rms), air temperature within 5 °C. Pairs are chosen without the battery columns and without engine speed; then the battery energies are compared.
*Explained* is the share of the battery's variation that twins have in common, the most that speed, road and weather could explain at this closeness. Five cars were open while the method was built. For the other 22, the 13,753 pairs (20 cars) and five predictions were
[pushed](https://github.com/Priyanshi507/ers-lens/commit/142c38c38f7a5143e25aa2f40d2f308deea537ed) before their battery data was opened, and judged once.

| Prediction (median car) | Needed | Result, 95% interval | Cars |
| --- | --- | --- | --- |
| RT1: battery alone, speed explains | at least 0.85 | 0.91 (0.89 to 0.94), **held** | 12 |
| RT2: engine used, speed explains | at most 0.30 | 0.13 (-0.06 to 0.32), **held** | 12 |
| RT3: cars whose twins differ more once the engine is used | at least 90% | 10 of 10, **held** | 10 |
| RT4: how many times more they differ | at least 3 | 4.0 (3.0 to 6.7), **held** | 10 |
| RT5: engine used for the same share of both twins, speed explains | at least 0.70 | 0.54 (0.14 to 0.77), **not held** | 9 |

**What it says.** The matching is good enough: when only the battery drives, twins agree. When the engine shares the work they do not, on the same road, in the same car, at the same speed. RT5 was the hope that one more fact, how long the engine ran, would bring
the answer back. It brings back part of it: how hard the engine works is hidden as well.

**Closest to Formula 1** (looked at afterwards, not predicted): in pairs where the engine ran all the way on both trips, speed explains 0.27 (8 cars, from -0.40 to 0.84). The spread follows the car. One reading, not tested: a car whose software always splits the work
in the same way gives much of it away by its speed, and one that varies the split does not. A Formula 1 team chooses its split, and can change it.

**What it does not say.** These are road cars, mostly at 50 to 65 km/h, whose engine may switch off; a Formula 1 battery works far harder and its engine never stops. No number here is a Formula 1 number. A twin matches a stretch and not the trip before it, so a method that keeps
count of the charge from the start could do better. Closer pairs (within 3 km/h) give the same picture (0.93, 0.00, and 0.49 for RT5). One car lacks some battery readings (16 pairs, left out; the verdicts were the same with them).

Reproduce: `python scripts/twins_ved.py prepare <unpacked dataset> <static data file>`, then `score` and `plot`

### Performance: the solver on a free GPU

Every speed-up below gives the same lap times as before (bit-for-bit for the last two rows),
measured on Kaggle's free Tesla T4 with predictions written before each run.

| Step (Australia, fine grid) | One backward pass | Full solve |
| --- | --- | --- |
| XLA, first layout | 12.57 s | 96.8 s |
| XLA, charge-last array layout | 7.05-7.50 s | 58 s |
| Hand-written CUDA kernel (`src/erslens/cuda_dp.py`) | 3.79 s | 30.6 s |

The kernel gives each (speed, charge) state one GPU thread that loops over the power commands,
so the physics step, the value-table lookup and the minimum run fused in registers. Its source
is also compiled as C++ and checked against a NumPy twin in the tests, so it is verified without
a GPU. It met its accuracy and full-solve predictions but not the 2x backward-pass prediction
(1.86-1.96x). Use it with `ERSLENS_DP_BACKEND=cuda` on any CUDA GPU; reproduce the comparison
with `scripts/kaggle_cuda_benchmark.md`.


## Live race-week predictions

Every race weekend, a scheduled workflow (`.github/workflows/raceweek.yml`, every two hours, on GitHub's
free runners) builds the circuit from qualifying, solves it on CPU (about two minutes), and commits a
prediction (clip or no clip) before the race starts; three hours after the race it measures real cars and
commits the verdict. Predictions are never rewritten. The one human step is the FIA's race recharge limit,
added with its source to `configs/rules_2026_races.yaml`: the pipeline stops and says so if it is missing.
Scoreboard: `predictions/2026/scoreboard.csv`; one file per race in `predictions/2026/`.

Each prediction also carries a calibrated forecast: the probability that real cars clip and the
expected speed drop with an 80% range, fitted on the 16 hindcast races (`scripts/calibrate_forecast.py`).
Tested leave-one-race-out before use, with pass marks written first: Brier score 0.144 (the
clip-or-not rule scores 0.1875, the base rate 0.244), size error 7.7 km/h against 12.0 for the raw
model, 13 of 16 real drops inside the range. The range is wide (22 km/h on average): the model gets
the direction right more reliably than the size.

![Calibrated probability of clipping and corrected speed drop against the model's drop](calibrated_forecast.png)

**Which cars clip in real races, by team and power unit maker.** Over 16 races (8,018 clean laps),
each team's share of laps that clip is compared with the whole field's at the same race. Teams differ
clearly (Ferrari +9.7 points, Racing Bulls -12.9), but grouping teams by power unit maker does not
stand out from chance groupings (exact test over all 69,300 regroupings, p = 0.20): teams sharing a
maker can be far apart. All three Ferrari-powered teams clip more than the field, a pattern seen only
after looking, so it is registered as a hypothesis for the 2027 season instead of claimed
(`scripts/pu_clipping.py`, research log 2026-12-02).

![Clip-share excess over the field by team, grouped by power unit maker](pu_clipping.png)

Is it simply that faster cars clip more? The rules suggest so (the electric power limit falls from
290 km/h), so this was predicted and tested with qualifying speed-trap readings, a different
session from the race laps measured. It does not hold: across teams the correlation is -0.41
(p = 0.90), across 171 race-team pairs -0.06. Straight-line speed does not explain why teams differ
(`scripts/speed_vs_clipping.py`, research log 2026-12-02).

![Team qualifying speed-trap excess against race clip-share excess](speed_vs_clipping.png)

**2027, registered in advance.** The whole 2027 season is forecast the same way with the ratified
2027 power unit rules (deployment 300 kW, harvesting 375 kW), under a protocol written before any 2027
session (research log, 2026-12-02): each race's probability and range are refitted on every race
measured before it, an adaptive range (adaptive conformal inference) is recorded beside it, and five
season pass marks (Brier score against two baselines, call accuracy, size error, range coverage) are
judged after the last race by `scripts/season_score.py`.

## Repository

```
configs/car_2026.yaml       car and regulation parameters (sources noted per value)
configs/rules_2026_races.yaml  per-race and qualifying recharge limits (sources noted)
configs/car_2026_q_*.yaml   the two ends of the calibration ridge (finding 8)
src/erslens/
    physics.py              forces, braking envelope, MGU-K speed taper (single shared implementation)
    simulate.py             lap simulator with 2026 energy rules (NumPy)
    jaxsim.py               differentiable simulator in JAX, verified against simulate.py
    energy.py               matched-speed estimator with elevation correction
    straightfit.py          3-parameter clipping fit (step and ramp models)
    laptime.py              time lost to clipping, with bounds over car parameters
    throttle.py             one shared definition of full-throttle running
    synthstraight.py        simulated straights for the ML experiment (JAX)
    gaussnet.py             neural network with calibrated Gaussian uncertainty (JAX, Optax)
    ingest.py               FastF1 loading, track and elevation profiles
    optimal.py              Strategy Lab method M1: dynamic programming over state of charge
    cuda_dp.py              the DP backward pass as one hand-written CUDA kernel (CuPy)
    gradopt.py              Strategy Lab method M2: gradient descent through the JAX simulator
    simple.py               simple deployment rules, tuned by exhaustive search
    strategy.py             S1-S7 measurements, legal-car sweep, per-race rules, convergence rule
    race.py                 finding 10: lap tables over charge levels and the race-level plan
    sectors.py              the FIA's per-race 250 kW deployment sectors on a track
    params.py, track.py, policies.py, synth.py   car parameters, track geometry, deployment rules, synthetic data
    openf1.py               OpenF1 and Jolpica clients (cached), the free source since F1's archive closed
scripts/
    derate_analysis.py      quality checks and full-throttle speed-loss detection
    multi_race.py           clipping across races, before/after comparison
    energy_real.py          matched-speed estimates on real races
    straight_real.py        parametric fits, model comparison, sensitivity
    energy_validate.py      estimator validation against simulated ground truth
    identifiability_demo.py finding 1
    ml_identifiability.py   finding 5
    ml_robustness.py        finding 5: seeds and capacity/data control
    laptime_real.py         finding 6 on real races
    laptime_stress.py       finding 6: accuracy when the method's assumptions are broken
    calibrate_car.py        finding 8: fit drag and engine power to pole laps
    strategy_run.py         finding 8: all Strategy Lab stages
    strategy_evaluate.py    finding 8: verdicts S1-S7
    fia_fix.py              finding 9: every circuit under the 250 and 350 kW caps
    fia_fix_verdicts.py     finding 9: verdicts F1-F4 and C1-C3
    fia_fix_figures.py      finding 9 figures
    rebase_compare.py       finding 3: straights measured whole across the start/finish line
    hindcast_2026.py        finding 8: the optimum against real races, full-throttle speed loss
    forecast_2027.py        finding 12: 2027 solves and the forecast rule
    lift_real.py            finding 13: real lift-and-coast against the model
    quali_test.py           finding 8: a qualifying push lap against real qualifying laps
    atlas.py, atlas_report.py, atlas_bound.py    finding 14: the 2026 observability map
    power_fall.py           the FIA's limit on cutting power: audit of the published laps, and its test (PF1-PF5)
    atlas_2027.py, atlas_2027_report.py          finding 14: the same map under the 2027 rules
    check_tracks.py         every saved track against the FIA's circuit length
    export_rules.py         the site's rule checker (site/rules.html) from committed results
    race_plan.py            finding 10: lap tables (GPU) and race plans
    sectors_run.py          finding 11: the 250 kW sectors against none and everywhere (P1-P3)
    gpu_benchmark.py        the solver on CPU and GPU, results checked for equality
    step_cost.py            operation and memory counts of one DP step (XLA cost analysis)
    cuda_benchmark.py       the CUDA kernel against XLA, results checked for equality
    export_site.py, export_strategy.py, export_fia.py, export_tracks.py   data for the site and for GPU runs
    kaggle_*.md             step-by-step runs on Kaggle's free T4
    (others)                diagnostics and checks referenced from the research log
tests/                      over 400 automated tests (physics invariants, estimators, optimizers, verdict logic)
site/                       the Explorer, Strategy Lab and FIA-fix pages (GitHub Pages)
docs/research_log.md        dated log of every decision, prediction and result
results/                    per-lap and per-race outputs
```

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
python -m pytest

python scripts/paper_numbers.py           # the paper's headline counts, sign tests and intervals from committed results (no GPU, ~10 s)

python scripts/identifiability_demo.py
python scripts/ml_identifiability.py
python scripts/ml_robustness.py
python scripts/laptime_stress.py
python scripts/energy_validate.py
python scripts/multi_race.py --session R --events Australia China Japan Miami Canada Austria Belgium
python scripts/energy_real.py --events Australia China Japan Miami Canada Austria Belgium
python scripts/straight_real.py --events Australia China Japan Miami Canada Austria Belgium
python scripts/laptime_real.py --events Australia China Japan Miami Canada Austria Belgium

# whole straights, every 2026 race so far (findings 3, 8, 13), from OpenF1
ERSLENS_SOURCE=openf1 python scripts/multi_race.py --rebase --session R --out results/multi_rebased_mid \
  --events "Australian Grand Prix" "Chinese Grand Prix" "Japanese Grand Prix" "Miami Grand Prix" \
  "Canadian Grand Prix" "Monaco Grand Prix" "Barcelona Grand Prix" "Austrian Grand Prix" \
  "British Grand Prix" "Belgian Grand Prix" "Hungarian Grand Prix" "Dutch Grand Prix" \
  "Italian Grand Prix" "Spanish Grand Prix" "Azerbaijan Grand Prix" "Bahrain Grand Prix" \
  "Singapore Grand Prix" "United States Grand Prix"
python scripts/hindcast_2026.py
python scripts/lift_real.py
```
GPU runs (free Kaggle T4 x2): `scripts/kaggle_rerun_certified.md` (findings 8-12) and
`scripts/kaggle_lift_coast.md` (finding 13).

Raw telemetry is Formula 1 timing data downloaded through [FastF1](https://github.com/theOehrly/Fast-F1)
and is not redistributed here. Since mid-October 2026 F1's timing archive requires an F1 TV
subscription ([FastF1 #978](https://github.com/theOehrly/Fast-F1/issues/978)), so races not
already cached are read from [OpenF1](https://openf1.org/)'s free recording of the same feed:
set `ERSLENS_SOURCE=openf1`. On six races both sources hold, the two agree on every check
(`python scripts/compare_sources.py`, research log 2026-10-30).

## Limitations

- **The solver's laps break one FIA rule, found 2026-12-23.** At full throttle a car may cut electrical power by only 50 or
  100 kW per second, by circuit, until it is below 100 kW (C5.12.6-C5.12.7). The solver switches from full deployment to
  full harvesting at once. In the published laps of finding 9, 101 of 119 full-throttle runs, at 17 of 18 circuits, break
  the rule (`python scripts/power_fall.py audit`). The solves behind findings 8 to 14 all ignore it, so they describe a freer
  car than the rules allow. The rule is now in the solver (`src/erslens/power_fall.py`), and 18 circuits were solved with and
  without it. It does not explain why the model's speed loss is too large: over the 11 races where real cars clip, the median
  ratio of model to real loss went from 1.99 to 2.65 (PF2, under 1.5 predicted), and the calls stayed at 13 of 16. By the
  written rule these predictions are not judged, because 4 of the 36 laps missed the convergence check (PF1). It costs 0.11 s
  a lap on average (research log, 2026-12-23), but the penalty that enforced the rule distorted some laps. Solved again on 2026-12-25 with a corrected solver: 34 of 36 laps pass and none is illegal, the calls
  are right at 12 of 16 races, the size ratio is 1.56, and two of the marks of findings 8 and 9 are no longer met by count
  (LG1-LG5, both findings). The laps are 0.10 s slower on average than the published ones (Japan left out). Findings 10 to 13 are not re-solved.
- The 350 kW limits are electrical power in the rules (C5.2.7, C5.2.8); the solver applies them at the wheels, so it deploys
  up to 5% too much and harvests up to 10% too little. Corrected in the new solver; findings 8 and 9 are solved again with it (above), findings 10 to 13 are not.
  Finding 14 was the first. Its predictions AT1-AT4 did not hold and its main statements are withdrawn
  (research log, 2026-12-24).
- Japan's track, found 2026-12-20: the qualifying lap it was built from is 7% short in the public data. Every model
  result at Japan solved before that date (in findings 8, 9, 12 and 13, and in the energy price and limit advisor) used
  it. All of them were re-run on the rebuilt track on 2026-12-22 and judged beside the records. One verdict would change:
  the ranking of circuits (Y1) rises from 0.58 to 0.66, over its 0.6 mark. Its 95% interval is 0.19 to 0.91 and it falls
  to 0.59 without one of four races, so Y1 stays recorded as not held and the model is still not used to rank circuits.
  One statement was wrong: a megajoule more of allowance is worth about 0.20 s a lap at Japan, not nothing. The totals of
  finding 13 become 14.4 to 9.8 MJ of lift-and-coast and 30.6 to 40.7 MJ of super-clipping. The other 19 tracks checked
  lie within 2% of the FIA's length. Finding 14 uses the rebuilt track (research log, 2026-12-20 and 2026-12-22).
- Finding 14 is a map for one model car on optimal laps at half fuel. Real cars differ and real drivers do not drive
  optimal laps, so it shows where charge could be seen, not that anyone can read a rival's battery. Its 2027 part
  assumes the shape of power curves the FIA has not published.
- Harvest limit correction, 2026-11-04: the model applied the MGU-K speed taper to harvesting as
  well as deployment, but the FIA's taper (C5.2.8) limits only power used to propel the car;
  harvesting is limited by the absolute 350 kW (C5.2.7). Fixed, and findings 8, 9 and 11 are
  re-run with it (2026-11-13): no verdict changed except P3 (13 to 14 of 14). The prediction that
  no solve would get slower by more than 0.02 s failed once (Bahrain, +0.026 s), traced to the
  solver's coarse harvest-price search; ten bisection steps fix it (0.003 s gap, research log 2026-11-13).
- Solver resolution: every DP solve carries a proven optimality gap (weak duality on the harvest
  price) on the model's own grid; in findings 8, 9 and 11, 535 of 538 solves are within 0.01 s
  (largest 0.015 s). The gap bounds lap time, not the strategy: two strategies within it can
  differ in whether they clip or where they harvest, and four verdicts switched that way between
  runs (research log, 2026-11-14). Grid and modelling error are covered only by the replay check
  (0.05 s) and the comparison with real laps (hindcast, finding 8).
- **The gap was stated too strongly, found 2026-12-23.** This page said solves were proven close to the best lap "on the
  model". The proof holds on the solver's grid only. A penalty at the finish line, blurred by that grid, makes the lap carry
  0.05-0.08 MJ of spare charge to the line. With a gentler penalty the same solver, on the same grid, finds laps 0.011-0.031 s faster
  on the three circuits tried, with the speed loss 0.4-1.4 km/h smaller. Findings that rest on lap-time
  differences of a few hundredths of a second should be read with that in mind (C3 of finding 9, for one). An independent
  method without a grid (`src/erslens/whole_lap.py`) finds a lap 0.034 s faster than the published one at the Netherlands. The published
  numbers are unchanged; the new solver uses the gentler penalty.
- Solver correction, 2026-11-03: where braking alone could recover more than the per-lap recharge
  limit, the DP could return a lap that ended below its starting charge (the price on harvest
  could not reach braking harvest). Fixed: braking harvest now follows the DP's command, the price
  search tests the planned harvest, and the convergence rule also requires the lap to keep its
  charge. Findings 8, 9 and 11 are re-run with the fixed solver; verdicts that changed are
  listed in each finding (research log, 2026-11-03 and 2026-11-04).
- The MGU-K taper formula (1800 − 5v kW below 340 km/h, 6900 − 20v kW from 340 to 345 km/h)
  is article C5.2.8 of the FIA 2026 F1 Regulations, Section C, Issue 21 (19 October 2026), as in
  the [2024 Issue 6](https://www.fia.com/sites/default/files/fia_2026_formula_1_technical_regulations_pu_-_issue_6_-_2024-03-29.pdf).
  The power-drop estimator (finding 2) does not depend on it.
- Results cover full-throttle straights only; one straight per circuit. A straight that
  crosses the start/finish line is measured whole only with `--rebase` (finding 3); one that
  ends in a fast corner cannot be measured.
- Car mass is assumed (768 kg plus a nominal fuel load); a 5% error shifts power drops by ~5%.
- Slipstream and Override Mode are not yet separated from clipping.
- From Miami, C5.2.8 iii limits deployment during power-limited periods to 250 kW below 310 km/h
  in race sectors that each race's FIA document names (Section B, Issue 09, B7.2.1 b xii).
  Finding 11 models them; findings 8, 9, 12 and 13 do not, and finding 11 bounds what they cost.
- The model's air density is sea level's (1.20 kg/m³) at every circuit in findings 8-13; Mexico City
  is about 2,240 m up. Engine power is not reduced for altitude either. `fia_fix.py --altitude`
  scales the density by circuit (research log, 2026-11-18; guide scripts/kaggle_altitude.md).
- Findings 8-12 use a car that cannot lift and coast; finding 13 adds the option and reports what
  changes. Real lift-and-coast is seen only when it lasts 60 m or more (about 0.7 s at 300 km/h):
  the telemetry samples at about 4 Hz.
- Time lost assumes pre-clip deployment is a fixed fraction of the regulation limit; when it
  is not, the estimate is biased high by up to about 0.06 s per lap. It needs about 4 s of
  full-throttle running before the speed peak, so short straights cannot be measured.
- Real battery data are not public, so validation relies on simulation and agreement between
  two estimators.

## Related work

The closest work is [Kleisarchaki (2026)](https://arxiv.org/abs/2603.01290), an HMM–POMDP
framework for inferring rival ERS state from telemetry, evaluated on synthetic races.
Optimal ERS control for known cars goes back to Limebeer, Perantoni and Rao (2014,
*International Journal of Control*); minimum-lap-time and race-level energy allocation for the
2014-2025 power unit were developed at ETH Zurich (Duhr, Buccheri, Balerna, Cerofolini and
Onder, *IEEE Transactions on Vehicular Technology* 72(6), 2023, and earlier papers). Two 2026 papers
optimise the 2026 car itself: [Saxena (2026, SSRN)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7045379)
schedules active aerodynamics together with deployment and harvest for one qualifying lap (direct
collocation, CasADi and IPOPT), and [Nguyen and Pulsipher (2026)](https://arxiv.org/abs/2608.27707)
use a minimum-lap-time problem at Suzuka under the 2026 rules as a test case for generalized
disjunctive programming, where their best solves stop at 2.2-3.7% optimality gaps on their model.
ERS-Lens is the empirical, observation-side complement: what an outsider can verify from public
data, with race recharge limits from the FIA's per-race documents, an optimality gap for
every solve on its own grid, and predictions checked against real 2026 laps.

For road cars, estimating an electric car's energy from its speed with a physics model is well established (for example
[Alhanouti and Gauterin, 2024](https://publikationen.bibliothek.kit.edu/1000168082)); finding 15 borrows that idea and finding 16 asks when it stops working.
Several public tools now estimate 2026 battery state or deployment from the same feed; none whose page was read (copies of October to December 2026) reports a test
against a recorded battery.

## Licence

Code: MIT. Data derived from OpenF1 and Jolpica (everything under `results/` and `predictions/`, and
the site's data files): CC BY-NC-SA 4.0, the licence of those sources; non-commercial use only. Independent work, not affiliated with Formula 1, the FIA or any team.
Contact: Priyanshi Sharma, [github.com/Priyanshi507](https://github.com/Priyanshi507).
