# Experiment index: every test, run and verdict in one place

Plain-language record for presenting: `docs/project_story.md`.
A reading guide to `docs/research_log.md` (the dated record, never edited after the fact; corrections are new entries).
Each row says what was asked, the prediction codes, the verdict **as it stands now**, where it ran and where the files are.
Rule for every row: predictions and pass marks were written in the log before the run; misses are reported.
Code names are reused over time (K1-K3, G1-G3, R1-R4, P1-P3, W1-W3 each mean different things in different entries); the date says which.

## 1. How things are run

| Where | Command | Used for |
|---|---|---|
| Mac terminal, repo with `.venv` active | `git am --keep-cr --whitespace=nowarn ~/Downloads/00NN-*.patch`, then `git push` | applying each patch (authored as Priyanshi507, no co-author lines) |
| Mac terminal | `python scripts/<name>.py` | detectors, hindcast, paper numbers, figures, site export (no GPU) |
| Kaggle, GPU T4 x2, Internet on, Persistence "Files only" | Cell 1 clone + `pip install -U "jax[cuda12]==0.11.2" cupy-cuda12x`; Cell 2 `scripts/fia_fix.py ...` (the DP solver) on both GPUs; Cell 3 `FileLink('<name>.zip')` | every DP solve; guide in `scripts/kaggle_<name>.md` |
| This workspace | read the zip, run `hindcast_2026.py` etc., judge against the written bars, commit, make the patch | judging; the shell here cannot reach F1 servers |

Kaggle guides, each a copy-paste of Cells 1-3: `kaggle_gpu_benchmark`, `kaggle_cuda_benchmark`, `kaggle_sectors`, `kaggle_fia_fix`, `kaggle_fia_fix_calendar`, `kaggle_race_plan`, `kaggle_rerun_strategy`, `kaggle_fia_fix_corrected`, `kaggle_rerun_fixed`, `kaggle_rerun_harvest`, `kaggle_race_fixed`, `kaggle_race_refined`, `kaggle_rerun_certified`, `kaggle_lift_coast`, `kaggle_quali`, `kaggle_altitude`, `kaggle_cars`.
Core solver call: `ERSLENS_DP_BACKEND=cuda PYTHONPATH=src python scripts/fia_fix.py --cars original --caps 250 350 --out results/<folder> --events ...`
with options `--lift-coast`, `--quali-rules`, `--push-lap`, `--altitude`, `--refine`, `--assume-recharge-mj`.
Judging: `scripts/hindcast_2026.py [--runs DIR] [--car low|high] [--altitude]`, `fia_fix_verdicts.py`, `quali_test.py`, `lift_real.py`, `paper_numbers.py`.
Test suite: about 200 tests (12 minutes); every patch ran it first.

## 2. The record, in order

| Date | Question | Codes and verdicts now | Run and results |
|---|---|---|---|
| 10-01 to 10-03 | Can drag, engine power and electric energy be recovered from speed traces? | Identifiability result (10-02): drag and power trade off exactly, so they are not separately identifiable from speed alone. ML experiment: P1 held, P2 held, P3' not held, P4 held; robustness R1 held, R2 not held; lap-time-loss chapter closed 10-03 | terminal and CPU; `results/energy`, `results/ml`, `results/ml_robustness`, `results/laptime` |
| 10-05 to 10-10 | Lap-time-optimal energy use ("Strategy Lab") | S1-S7 on three cars (10-28, final table with the corrected rules): S1 held; S3 and S4 held on two of the three cars; S5, S6, S7 not held. Per-car numbers in the 10-28 entries. Convergence rule enforced 10-10 | CPU then Kaggle; `results/strategy*` |
| 10-15 to 10-22 | Is the car model right? | Calibration fails its acceptance rule; drag and power lie on a ridge; two cars at the ends of it (`car_2026_q_low/high.yaml`) | `results/calibration*` |
| 10-18 | The energy rules were wrong | corrected before any re-run; small effect | log entry |
| 10-30 to 10-31 | Do the findings hold on every other 2026 race? | E1 not held (2 of 8 races at 80%); E2 held as written, not informative; E3 not held | OpenF1; `results/multi_season`, `laptime_season` |
| 10-31 | GPU for the solver | G1 not held; G2 not held; L1 held | `scripts/kaggle_gpu_benchmark.md` |
| 11-01 to 11-03 | Did the FIA's Miami fix change super-clipping? | C1 held 16 of 18 (later 15 of 18), C2 not held, C3 not held (later held) | `kaggle_fia_fix*`, `results/fia_fix*` |
| 11-02 | Hand-written CUDA backward pass | K1 held, K2 not held (1.86-1.96x), K3 held | `kaggle_cuda_benchmark.md` |
| 11-02, 11-13 | Whole-race energy plans | W1 not held (2 of 4), W2 not held (3 of 4), W3 not held (3 of 4) | `kaggle_race_plan`, `kaggle_race_refined` |
| 11-03 | The FIA's real 250 kW sectors | P1, P2 held 14 of 14; P3 held 14 of 14 | `kaggle_sectors.md`, `results/sectors*` |
| 11-04 | A modelling error found and fixed; everything re-run | recorded in the log | `kaggle_rerun_fixed.md` |
| 11-13 | Harvest limit corrected; price resolution; optimality certificate | H1 not held, H2 held, H3 held; F1 not held (10 of 12); R1-R4 held (certificate: gap at most 0.003 s with ten steps) | `kaggle_rerun_harvest`, `kaggle_race_refined` |
| 11-13 to 11-14 | Does the model reproduce 2026 clipping, circuit by circuit? (hindcast) | first Y1 0.79 held, Y2 11 of 16 not held; **corrected 11-14** (first measure included braking): **Y1 not held, 0.58; Y2 held, 13 of 16** | `hindcast_2026.py`, `results/fia_fix_calendar_c` |
| 11-14 | Certified re-run of everything | K1 held (535 of 538 solves certified), K2 not held, K3 not held; G1 held, G2 not held (14-17 of 18), G3 held (144 of 144) | `kaggle_rerun_certified.md` |
| 11-14 | Lift-and-coast as a choice | LC0-LC3 held, LC4 not held (ratio 1.64, bar 1.5) | `kaggle_lift_coast.md`, `results/fia_fix_calendar_lc` |
| 11-14 | Real lift-and-coast in telemetry | RL1 not held (-0.01), RL2 not held (64%), RL4 not held (real median 0 m); RL3 see log | `scripts/lift_real.py` |
| 11-14 to 11-15 | Out of sample, protocol fixed first | O1 Mexico City held (model: no clipping; real 18% of laps, 1.0 km/h); O2 withdrawn | `results/oos_real` |
| 11-15 | 2027 forecast frozen | SHA-256 73961e97...0f310f, tag `forecast-2027-v1`, Zenodo 10.5281/zenodo.24238738, OSF fh6mx | `results/forecast_2027*` |
| 11-16 | Is the size error the session (qualifying)? | QL1 not held (0.45), QL2 not held (1.94), QL3 not held, QL4 held (6 of 7) | `kaggle_quali.md`, `results/quali_*` |
| 11-17 | Uncertainty added after the runs (description only) | C1 15 of 18 p=0.008; LC2 17 of 17; Y2 13 of 16 p=0.02; QL4 6 of 7 p=0.13; Y1 interval 0.10-0.86 | `paper_numbers.py` (patch 0076) |
| 11-18 | Is the size error air density? | D1 held, D2 held (Y1 0.579 to 0.596, still under 0.6), D3 held, D4 held (Mexico: 0.00 MJ, 0.0 km/h) | `kaggle_altitude.md`, `results/fia_fix_calendar_alt*` (patches 0077-0079) |
| 11-18 | Is the size error the car? | S1 not held (3.30), S2 not held (2.97), S3 held (0.66, 0.76), S4 not held (Y2 11 and 12 of 16); neither calibrated car is a candidate | `kaggle_cars.md`, `results/fia_fix_calendar_low/high` (patches 0080-0081) |
| 11-21 | Las Vegas out of sample (O1) | limits from the FIA PDF (race 8.0 MJ, qualifying 6.0, 50 kW/s); qualifying dry; **prediction: clip** (24.1 km/h), written 11-21 before the race; **held**: real clip share 90.2% of 194 clean laps, median 12.0 km/h (model 2.0 times too large); scheduled judge failed on a date mismatch, fixed (0098), judged by hand with the same code | `kaggle_lasvegas.md` Part A, `results/oos_lasvegas` |
| 11-21 | What a megajoule is worth | EP1 held (18 of 18: the price is a lap-time value); EP2 not held, reversed (lowered-limit circuits 0.060 vs 0.242 s/MJ); EP3 not held, reversed (-0.41) | `kaggle_lasvegas.md` Part B, `scripts/energy_price.py`, `results/energy_price_85/80` |
| 11-21 | Can the model predict the FIA's next limits? | rule fixed first (super-clip ≥ 4.0 MJ at 8.5 MJ → limit below 8.5); calls written 11-21 before the documents: FL1 Qatar below 8.5 (6.10 MJ), FL2 Abu Dhabi below 8.5 (4.91 MJ); a public May plan of qualifying limits suggests FL1 may fail; **FL1 held** (Qatar document 11-25: race 8.0 MJ, qualifying 6.5); **FL2 not held** (Abu Dhabi document 12-03: race 8.5 MJ, qualifying 6.5); 1 of 2 | `kaggle_fia_limits.md`, `results/fia_limits_forward` |
| 11-21 | Limit advisor: the qualifying limit that meets the FIA's 2-4 s target, against the FIA's choices | LA1 held (20 of 20); **LA2 held, Spearman 0.86 with the FIA's own limits**; LA3 not held (6 of 17), as expected from the size error | `kaggle_advisor.md`, `scripts/limit_advisor.py`, `results/advisor` |
| 11-21 | Instant limit advisor: a network trained on the certified solves, tested on circuits it has not seen | ML1 held (RMSE 2.15 s vs baseline 4.94); ML2 not held (coverage 62%, overconfident); ML3 held (Spearman 0.66 with the FIA, no solver); ML4 held (beats linear 2.70) | `scripts/surrogate.py`, `results/surrogate` |
| 11-21 | Honest error bars for the instant advisor (nested conformal) | CP1 held (91.7% coverage, was 62%); CP2 held (median half-width 4.24 s); uneven by circuit (Belgium, Miami 4 of 9) | `scripts/conformal.py` |
| 11-21 | Race-week pipeline: predictions made and judged automatically every race | engineering, not a test; reproduces the Mexico City prediction on CPU (0.856 km/h) | `scripts/raceweek.py`, `.github/workflows/raceweek.yml`, `predictions/2026/` |
| 12-02 | Calibrated forecasts: probability of clipping and corrected size with an 80% range | PF1 held (Brier 0.144 vs base rate 0.244); PF2 held (vs hard rule 0.1875); PS1 held (MAE 7.7 vs 12.0 km/h); PS2 held (13 of 16 inside); range wide (22 km/h); Barcelona the one confident miss | `src/erslens/calibrate.py`, `scripts/calibrate_forecast.py`, `results/calibrated` |
| 12-02 | 2027 season protocol (registered, not yet run) | S1-S5 to be judged after the last 2027 race; N < 10 judged races declares nothing | `scripts/raceweek.py` SEASONS, `scripts/season_score.py` |
| 12-02 | Real clipping by team and power unit maker (exploratory) | maker beyond team not shown (p = 0.195, exact); teams differ (Ferrari +9.7, Racing Bulls -12.9 points); Ferrari pattern registered as HF for 2027 | `scripts/team_map.py`, `scripts/pu_clipping.py`, `results/pu_clipping` |
| 12-02 | Do cars faster in a straight line clip more? (qualifying speed trap vs race clipping) | SP1 not held (Spearman -0.41, p = 0.90); SP2 not held (-0.06 over 171 race-team pairs); speed does not explain team differences | `scripts/speed_traps.py`, `scripts/speed_vs_clipping.py`, `results/speed` |
| 12-03 | Does a team's clipping carry over from race to race? (forecast from earlier races only) | TP1 held (error 6% below the field); TP2 not held as registered (undefined at Singapore, where no one clipped); without that race 0.26, 95% 0.10 to 0.43, decided after the run | `scripts/team_persistence.py`, `results/team_persistence` |
| 12-02 | Do verdicts hinge on the 3 km/h and one-half cut-offs? (20 pairs) | R1 held (call beats majority in 20 of 20); R2 held (live verdicts unchanged in all); 10 to 15 of 16 right across the grid | `scripts/robustness.py`, `results/robustness` |
| 12-08 | Overtake audit: how much straight-line speed did Overtake mode give, race by race? (OA1-OA6) | V1 failed twice (0.208 s, then 0.116 s; 0.10 s needed), so the registration ended with no OA verdict | `configs/overtake_2026.yaml`, log 2026-12-08 |
| 12-12 | Power-unit health monitor, pilot | V1 passed; PH1 failed (0 of 4 reported faults flagged); PH2 and PH3 passed only because the detector never alarmed | `scripts/pu_health_diagnose.py`, log 2026-12-12 |
| 12-15 | Power-unit health monitor, second design (A2) | V1 passed; C1 failed (1 of 4 incident windows ready, 3 needed); detector not run, no PH verdict | log 2026-12-15 |
| 12-16 | Power-unit health monitor, third design (A3), to be judged on 2027 races | development run 1: no alarm level meets the false-alarm target; a tyre bug fixed; corrected run still to do | `scripts/pu_health_a3_explore.py`, log 2026-12-16 |
| 12-16 | Blind 2027 test of public energy estimators | registered, not yet run | log 2026-12-16 |
| 12-20 | Track check against the FIA's circuit lengths | 19 tracks at 0.980-1.015 of the official length; Japan 0.927, rebuilt | `scripts/check_tracks.py` |
| 12-22 | Japan re-run on the rebuilt track: hindcast and 2027 forecast | China check exact; Japan's model drop 28.7 to 42.1 km/h (real 46.0); Y1 0.58 to 0.66, recorded verdict unchanged; Y2, C1-C3 and the forecast unchanged |
| 12-22 | Japan re-run, the other 31 solves: lift-and-coast, air density, calibrated cars, qualifying lap, energy price, limit advisor, networks | China check exact; no verdict of LC, D, S, QL, EP, LA, RL, ML or CP changes; the energy price at Japan is 0.20 s/MJ, not 0; network-advised ranking 0.66 to 0.84 | `scripts/japan_rebuilt.py`, `results/japan_rebuilt` |
| 12-22 | ERS-Lens Gauge: battery charge from speed, against broadcast battery graphics (G0) | gate not met: 44 readings from 3 drivers, 4 drivers needed; never scored against real charge | `scripts/gauge.py`, `results/gauge` |
| 12-22 | Observability atlas 2026: where could charge show in the speed trace? | P1 not held (13 of 20, 16 needed); P2 held (15 of 20, 10 needed) | `scripts/atlas.py`, `results/atlas` |
| 12-22 | Observability atlas 2027 | B1 held (20 and 15 of 20, 12 needed); B2 held (19 and 19 of 20, 18 needed) | `scripts/atlas_2027.py`, `results/atlas_2027` |
| 12-23 | The FIA's power-reduction limit in the solver (PF1-PF5): does it explain the size error? | PF1 not held (32 of 36 laps converged, none illegal), so PF2-PF5 are not judged; as printed: size ratio 1.99 to 2.65, calls 13 to 13, C1 17 and C3 18 of 18. The rule does not explain the size error | `scripts/power_fall.py`, `results/power_fall` |
| 12-23 | Finding 14 solved again with the FIA's power-cut rule and electrical limits (AT1-AT4) | none held: AT1 13, AT2 7, AT3 8, AT4 13 circuits (18, 10, 10, 19 needed). 21 of 180 laps failed the solver's own checks. AT2 is 8 with every circuit counted, so finding 14's main statements are withdrawn | `scripts/atlas.py --legal`, `results/atlas_legal` |
| 12-24 | Corrected solver tested on 69 hard laps, and against an independent method without a grid | all laps pass the solver's checks; at the Netherlands the independent lap is 0.034 s faster than the published one | `scripts/check_solver.py`, `scripts/check_against_whole_lap.py`, `results/whole_lap_check.json` |
| 12-24 | Blind battery test on a real car: Tesla Model 3 at Laguna Seca, public recording, estimate sealed first | EV1 held (6.7%, 10% needed), EV3 held (6.8%), EV2 not held (2 of 3 laps inside) | `scripts/blind_ev_public.py`, `results/blind_ev_tesla` |
| 12-24 | Finding 14 with the corrected solver (BM1-BM4) | **none held**: 13 of 20 circuits solved (9 of 180 laps not found by the price search), 13, 5 and 100 where 18, 11 and 150 were needed; seven circuits solved again with restarts, no new prediction: 17 of 20 solved, steps below 1.5 MJ visible at 17 of 17, 2.5 and 3 MJ the same at 10 | `.github/workflows/map.yml`, `scripts/atlas.py --balanced` |
| 12-25 | Is the speed loss too large because race laps were compared with a model on qualifying corners (RP1-RP5)? | 3 of 5 held, **not adopted**: median size ratio 2.07 to 0.82 (RP2), but the mean error fell to 0.67 of the old one, not 0.6 (RP3), and 12 calls were right against 13 (RP4); Japan 6.7 against a real 46 km/h | `scripts/race_inputs.py`, `configs/race_inputs_2026.json` |
| 12-25 | How much do real cars charge in slow corners? Formula 1's battery graphic, China lap 27 (exploratory) | 1.32 and 1.04 MJ in 6 s, at most 0.18 MJ of it from braking; the model stores 0.58-0.80 MJ there | `scripts/broadcast_corners.py`, `results/broadcast_corners.json` |
| 12-25 | Findings 8 and 9 again under the FIA's power-cut rule with the corrected solver (LG1-LG5) | LG1 held (34 of 36 laps, none illegal), LG2 **not held** (13 of 18, 15 needed), LG3 **not held** (16 of 18, 17 needed), LG4 **not held** (12 of 16, 13 needed), LG5 held (0.70). Two circuits miss a lap and count against each. The first run solved one limit twice by mistake; the 18 laps were solved again | `scripts/legal_calendar.py`, `.github/workflows/legal-calendar.yml` |
| 12-25 | The six laps no search had found (findings 8, 9, 14) | all found, no verdict attached: 15 and 18 of 18 circuits for finding 9, 13 of 16 calls, map solved at 20 of 20 with every step below 1.5 MJ visible | `scripts/missed_laps.py`, `results/missed_laps` |
| 12-25 | Second blind battery test: eleven laps, estimate sealed first | EV1 (6.3%), EV2 (11 of 11), EV3 (5.9%) and EV4 (Spearman 0.90) all held; same model of car and same track as the first | `scripts/blind_ev_public.py`, `results/blind_ev_tesla_june` |
| 12-29 | Second forecast for every 2027 race, with race corner speeds (RS1-RS3) | registered before any 2027 session, not yet run; a fault that would have solved 2027 races on 2026 tracks is mended | `scripts/race_forecast.py`, `scripts/rehearse_2027.py` |
| 12-23 | Blind battery test on a real electric race car (EV1-EV4) | method and marks fixed; no real data yet; on 300 simulated cars the median error is 3.3% | `scripts/blind_ev.py`, `results/blind_ev` |
| 12-30 | Does speed hide the battery of real hybrid cars too? (real twins, Vehicle Energy Dataset) | RT1-RT4 held (battery alone 0.91, engine used 0.13, 4 times the difference, 10 of 10 cars); RT5 not held (0.54, needed 0.70) | `scripts/twins_ved.py`, `results/twins_ved` |

- 2026-11-21: paper draft 9 (new section 8, From Model to Tool: energy price, limit advisor with Figure 5, instant advisor, FIA calls; 48 judged, 26 held, 22 not; `scripts/paper_figures.py` adds `docs/paper_advisor.png`).
- 2026-11-18: paper draft 8 (answer first, plain-language section, figures 1 and 5 from committed results via `scripts/paper_figures.py`, tests D and S in Appendix Table A1, 201 tests).

## 3. What the project now says

- Direction is right: raising the super-clip limit raises super-clipping (C1, LC3), moves energy out of lift-and-coast (LC2), and qualifying and race move the same way (QL4).
- Size and ranking are not: the model clips 1.9-7 times too much at six circuits, and Y1 does not hold. Tested and not the cause: session (QL2), lift-and-coast (LC4a), air density (D1-D3), the car along the calibration ridge (S1-S2), the speed taper and the grid.
- Calibrated, the forecast says how sure it is: a probability of clipping (Brier 0.144, better than the hard
  rule's 0.1875) and a corrected size with an 80% range (13 of 16 inside), leave-one-race-out (log 2026-12-02).
- The model orders circuits by harvesting difficulty as the FIA does (LA2, 0.86), though it overstates the size.
- The published solver ignored the FIA's limit on how fast power may be cut (C5.12.6-7); 101 of 119 full-throttle runs of its laps break it. Adding it does not explain the size error (PF1-PF5, log 2026-12-23).
- "Proven" optimality gaps hold on the solver's grid, not on the model; three laps tried were a few hundredths of a second from better ones (log 2026-12-23).
- Untested: battery not full at the line, deployment held back by teams, slipstream.
- Out of sample: 3 of 3 judged calls right (Mexico City no clip; Las Vegas and Abu Dhabi clip; O1 held at 2 of 2). Qatar was called automatically before its race (clip, 19.9 km/h) and closed unjudged: its reference lap split the main straight, so the call was made on the wrong stretch, where the lap checks kept 2 of 945 race laps. The job's first judgement on those 2 laps is voided into the record (log 2026-11-30).

## 4. Errors found and how each was handled

First hindcast included braking (corrected 11-14, Y1 0.79 to 0.58); rules error 10-18; modelling error 11-04; harvest-limit error 11-13; Mexico City command quoting 11-18 (a fault in the guide, not the model); stale numbers in finding 2 (11-13). None was hidden: each is its own dated log entry.
