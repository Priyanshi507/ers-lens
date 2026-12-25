# ERS-Lens: the whole project in one place

A record to present from: what the project asks, what was built, every test and how it came out,
what failed, and how to answer the questions a jury is likely to ask. Every number here comes from
`docs/research_log.md` (the dated record) or `docs/experiment_index.md` (one row per test).
Last updated 25 December 2026.

## 1. The 30-second version

In 2026 Formula 1 cars get half their power from a battery that must be refilled every lap. One
way to refill it is "super-clipping": at the end of a straight, at full throttle, the motor turns
into a generator and the car slows down. Fans and drivers disliked it, and from the Miami Grand
Prix the FIA raised the power allowed for it from 250 to 350 kW. I asked whether that fix changed
super-clipping. I built a solver that finds the fastest way to use the battery on every
real 2026 circuit, for a simplified car, wrote every prediction down before running it, and checked the solver against
what real cars did. The answer: the change made super-clipping shorter, not smaller, and moved
energy out of lift-and-coast. I then turned the solver into tools a regulator can use: the lap-time
value of each megajoule of battery allowance, and a limit advisor that, given only the FIA's stated
target, ranks the circuits almost exactly as the FIA did (rank correlation 0.86).

## 2. The problem in plain words

- The battery holds 4 MJ, and the FIA caps how much can be put back each lap (5 to 9 MJ depending on
  the circuit and session).
- Energy comes back under braking, by lifting off early (lift-and-coast), or by super-clipping.
- Super-clipping makes cars slow down on straights at full throttle: confusing to watch, and a
  safety concern because a following car closes fast.
- The FIA's tools: the super-clip power limit (raised to 350 kW from Miami) and the per-circuit
  recharge limit. Nobody had a way to say, before a race, what a given setting does at a given
  circuit. That is the gap this project fills.

## 3. What I built

| Part | What it does |
|---|---|
| Track builder (`scripts/export_tracks.py`) | turns the fastest qualifying lap from public OpenF1 data into a track: corner speed limits, straights, elevation |
| Lap solver (`src/erslens/optimal.py`, `cuda_dp.py`) | dynamic programming over position, speed and battery charge; finds the fastest lap under the rules; written in JAX with a hand-written CUDA kernel and a NumPy twin that checks it |
| Optimality certificate | every solve comes with a bound on how far it can be from the best lap on the solver's own grid (weak duality, T ≥ J(p) − p·B); solves are kept only if the gap is tiny. The grid itself can cost a few hundredths of a second |
| Second solver (`src/erslens/whole_lap.py`) | solves the whole lap at once with a different method and no grid; checks the main solver's laps |
| Solver with the FIA's power-cut rule (`src/erslens/power_fall.py`) | the laps above were solved without one rule, the limit on how fast electrical power may be cut (C5.12.6-7); this one obeys it |
| Real-lap detectors | find super-clipping and lift-and-coast in real 2026 telemetry |
| Energy price | the solver's multiplier p: seconds of lap time per extra MJ of allowance |
| Limit advisor (`scripts/limit_advisor.py`) | the qualifying limit per circuit that meets the FIA's target |
| Instant advisor (`scripts/surrogate.py`) | neural-network ensemble trained on the certified solves: predicts super-clipping for a new circuit in seconds |
| Race-week pipeline (`scripts/raceweek.py`) | every race weekend, on GitHub's free servers: track from qualifying, prediction committed before the race, verdict after; never rewritten |
| Rule checker web page | compares any two of 14 rule sets at every circuit, next to real cars |
| Tests | about 500 automated tests, including tests of the numbers in the text |

Runs: GPU solves on free Kaggle T4 GPUs (no money spent); the rest on a laptop and GitHub's
free runners. About 3,500
saved solves.

## 4. How I worked

- Every test has its predictions and pass marks written in the dated research log before any run.
- Failures are reported as failures. Corrections are new dated entries; nothing is edited afterwards.
- Out-of-sample: the procedure was fixed first, then applied to a race whose data had not been opened
  (Mexico City, predicted after it was run) and to races not yet run (Las Vegas onward).
- The 2027 forecast was frozen before 2027: SHA-256 73961e97…0f310f, git tag `forecast-2027-v1`,
  Zenodo DOI 10.5281/zenodo.24238738, OSF registration osf.io/fh6mx.
- One command (`scripts/paper_numbers.py`) rebuilds the paper's counts from the saved solves.

## 5. Everything that was tested, in order

| When | Question | Outcome |
|---|---|---|
| Early Oct | Can drag, engine power and battery energy be read from speed traces? | No: drag and power trade off exactly. A neural network looked accurate but was confidently wrong on cars unlike its training cars (90% intervals covered 3%) |
| Oct | Optimal energy use ("Strategy Lab") | partly held; convergence rule made strict |
| Oct | Is the car model right? | calibration failed its own rule; drag and power lie on a ridge |
| 30-31 Oct | Do findings hold on every 2026 race? | not held (E1, E3) |
| 1-3 Nov | Did the Miami fix change super-clipping? | C1 held 15 of 18 races (sign test p = 0.008) |
| 3 Nov | The FIA's real 250 kW zones | held 14 of 14 |
| 4 Nov, 13 Nov | Two modelling errors found and fixed; everything re-run | logged |
| 13-14 Nov | Does the model reproduce 2026 circuit by circuit? (hindcast) | Y2 held (clips where real cars clip, 13 of 16); Y1 not held (ranking 0.58, bar 0.6); model's speed loss about 1.9 times real |
| 14 Nov | Lift-and-coast as a choice | LC2 held 17 of 17 (energy moves out of lift-and-coast); size still too large (LC4) |
| 14 Nov | Real lift-and-coast in telemetry | rare in real laps |
| 14-15 Nov | Out of sample, Mexico City | right (no clipping, as real cars) |
| 15 Nov | 2027 forecast | frozen and registered |
| 16 Nov | Is the size error qualifying vs race? | no (QL2); directions agree at 6 of 7 races (QL4) |
| 18 Nov | Is it air density? | no (D1-D4 held, nothing changes) |
| 18 Nov | Is it the car's drag and power? | no; calibrated cars are worse (S1, S2, S4 not held) |
| 21 Nov | Las Vegas out of sample | prediction "clip" (24.1 km/h) pushed before the race |
| 24 Nov | Las Vegas judged | held: real clip share 90.2%, median 12.0 km/h (model 2.0 times too large); O1 2 of 2 |
| 21 Nov | What is a megajoule worth? | EP1 held 18 of 18: the price is a true lap-time value (0.36 s/MJ at Baku, 0 at Monaco) |
| 21 Nov | Do the FIA's lowered limits follow that value? | no, reversed: they sit where super-clipping is heaviest, consistent with the regulation's own criterion (an observation, not a test) |
| 21 Nov | Predict Qatar's and Abu Dhabi's limits before the FIA | calls "below 8.5 MJ" written before the documents; a public May plan suggests Qatar's may be wrong |
| 21 Nov | Limit advisor vs the FIA's choices | LA2 held: Spearman 0.86 over 17 circuits; LA3 not held (model too strict), as predicted |
| 29 Nov | Qatar called automatically | clip, 19.9 km/h, pushed after qualifying |
| 2 Dec | Straight-line speed tested as the reason teams differ | not held (SP1, SP2): faster cars do not clip more; team energy management is what is left |
| 2 Dec | Cut-offs checked: 20 pairs of threshold and race cut | verdicts hold at every pair (R1, R2 held); published pair kept, not the best-scoring one |
| 2 Dec | Real clipping by team and maker, from timing data | teams differ; maker grouping not significant (p = 0.20); Ferrari pattern registered as a 2027 hypothesis |
| 2 Dec | 2027 season protocol registered before any 2027 session | refit before each race, adaptive range beside it; pass marks S1-S5 for the season |
| 2 Dec | Calibrated forecasts: a probability and an 80% range, scored leave-one-race-out | 4 of 4 held: Brier 0.144 (hard rule 0.1875), size error 7.7 vs 12.0 km/h, 13 of 16 inside; range wide; now in every race-week prediction |
| 30 Nov | Qatar not measurable | 2 clean laps of 945; the job had judged on them; voided by the 20-lap floor, bug fixed |
| 26 Nov | Qatar limit document | FL1 held: race 8.0 MJ (call: below 8.5); limits entered so the pipeline predicts the Qatar race |
| 3 Dec | Does a team's clipping carry over race to race? | TP1 held (6% better than the field); TP2 not held as registered: a gap in the plan, reported with the variant beside it |
| 3 Dec | Abu Dhabi limit document | FL2 not held: race 8.5 MJ (call: below 8.5); limits entered so the pipeline predicts the Abu Dhabi race |
| 6 Dec | Abu Dhabi judged, the first forecast with a probability and a range | right: called 92% likely and 12 km/h (2.0-24.4); real 88% of laps, median 7 km/h |
| 21 Nov | Instant advisor: a neural network trained on the certified solves, tested on unseen circuits | 3 of 4 held: error 2.15 s vs 4.94 baseline, ranks like the FIA at 0.66 with no solver, 7 s instead of GPU hours; its own error bars were too narrow (62% coverage); fixed with nested conformal calibration to 91.7% (CP1, CP2 held) |
| 8-9 Dec | Overtake audit: how much speed does Overtake mode give? | the data check failed twice, so it ended with no verdict |
| 12-16 Dec | Power-unit health monitor | pilot failed (0 of 4 reported faults flagged); a redesign waits for 2027 |
| 20 Dec | Every track against the FIA's circuit lengths | Japan's was 7% short; rebuilt and every result there re-run, no recorded verdict changed |
| 22 Dec | Battery charge from speed, against F1's broadcast graphics | too few readings (3 drivers, 4 needed); never scored |
| 22-25 Dec | Where on each circuit could the battery's charge show? | first map broke the power-cut rule; the next two obeyed it and none of their eight predictions held; all 20 circuits now solved, a low battery shows at every one (seen, not predicted) |
| 23 Dec | Does the missing power-cut rule explain the size error? | no; 4 of 36 laps failed the solver's check, so four of the five predictions were not judged |
| 24 Dec | Blind test against a real battery: a Tesla Model 3 at Laguna Seca | median error 6.7% (10% allowed); one of three laps fell outside its range, so that mark failed |
| 25 Dec | The same blind test again, eleven laps of a second recording | all four marks held: median error 6.3%, 11 of 11 laps inside the range, laps ranked at 0.90 where mean speed gives 0.04 |
| 25 Dec | Corners at race speed: do they fix the size error? | 3 of 5 marks held, not adopted; typical size close, Japan missed badly |
| 25 Dec | Do findings 8 and 9 survive the FIA's power-cut rule? | 2 of 5 marks held: 350 kW is never slower at the 16 circuits solved and adds super-clipping at 13, under the marks of 17 and 15 of 18; clip calls 12 of 16. With two missing laps found since: 18, 15 and 13, for information |

## 6. Main findings

1. The 350 kW change made super-clipping shorter but not smaller, and moved energy out of
   lift-and-coast (C1, LC2).
2. The model gets directions right and sizes wrong: about 1.9 times too much speed loss where real
   cars clip. Tested and ruled out as causes: session, lift-and-coast, air density, the car's drag
   and power.
3. A megajoule of allowance is worth very different amounts by circuit (0 to 0.36 s per lap), and
   the price passes a strict check at all 18 circuits.
4. The FIA lowers limits where super-clipping is heaviest, not where energy is most valuable.
5. Given only the FIA's stated 2-4 s target, the advisor orders the circuits like the FIA (0.86).

## 7. What did not work, said plainly

- Circuit ranking of race speed loss: 0.58, under the 0.6 bar (Y1).
- Size of the speed loss: about 2 times too large. Race corner speeds, a measured push limit and charging in
  corners (25 Dec) bring the median ratio to 0.82 on 14 untouched races, but two of five marks failed (RP3,
  RP4) and Japan comes out at 6.7 against a real 46 km/h, so they are not adopted.
- The strategy and whole-race tests in October and November mostly failed (W1-W3, E1, E3).
- The first hindcast measure included braking and had to be corrected (Y1 went from 0.79 to 0.58).
- Two modelling errors and one rules error were found and fixed, each in its own log entry.

## 8. Still open

- The 2027 season, under the protocol registered on 2 December 2026 (S1-S5, judged after the last race),
  and hypothesis HF (Ferrari-powered teams clip more than the field).
- How much real cars charge the battery in corners, measured without using the speed loss.
- The published maps and forecasts were solved without the FIA's power-cut rule; findings 8 and 9 have been solved again with it. Not modelled at all:
  slipstream, traffic, deployment held back by teams.

## 9. Who could use this

- Regulators: check a recharge limit or power limit circuit by circuit before an event; the
  advisor proposes limits for a new circuit from its qualifying lap.
- Teams: the price says where battery allowance matters for lap time; a team's own car data would
  turn the model's directions into sizes.
- Broadcasters: explain why cars slow on a straight and what one megajoule is worth here.
- Researchers: every prediction, pass mark and miss is public and can be re-run.

## 10. Questions a jury may ask, and honest answers

- *Your model gets the size wrong. Why trust it?* I use it only for directions and orderings, and
  test both: directions held (C1, LC2, QL4); ordering by harvesting difficulty matches the FIA at
  0.86. Size is stated as a limitation, with the causes ruled out and one improvement that failed its marks.
- *Isn't 0.86 just luck after many tries?* It was one test with its bar (0.5) written first; the
  target (4 s) is the FIA's own number and the limit grid is the regulation's range. Nothing was tuned.
- *Why dynamic programming and not machine learning?* The rules are hard constraints and the answer
  must be close to optimal and say how close; DP gives a bound on its own grid. My early neural-network experiment showed how
  a learned model can look accurate and be confidently wrong.
- *Is any of this specific to 2026?* The method takes any rule set; the 2027 forecast already uses
  it, frozen in advance.
- *How do I know you didn't change predictions after seeing data?* Dated log in git, public
  repository, frozen forecast with hash, DOI and OSF registration.
- *What would you do with team data?* Measure drag and power, which public data cannot separate,
  and fix the size error.

## 11. Words

- Super-clipping: harvesting at full throttle at the end of a straight; the car slows.
- Lift-and-coast: lifting off before braking to harvest.
- Recharge limit: MJ per lap the battery may be refilled; set per circuit by the FIA.
- Certificate / proven gap: a bound on how far a solve is from the best possible lap.
- Pre-registration: writing predictions and pass marks before the data or run.
- Spearman: rank correlation, 1 is the same order.

## 12. Numbers to remember

15 of 18 races (C1) · 13 of 16 (Y2) · 0.58 (Y1) · about 2 times (size) · 17 of 17 (LC2) · 18 of 18 (EP1)
· 0.86 (LA2) · 180 of 180 advisor solves converged · about 500 tests · about 3,500 solves · frozen forecast
DOI 10.5281/zenodo.24238738.
