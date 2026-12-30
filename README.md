# ERS-Lens

**What public data can, and cannot, reveal about the hidden batteries of 2026 Formula 1 cars.**

[![tests](https://github.com/Priyanshi507/ers-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/Priyanshi507/ers-lens/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/1398479036.svg)](https://doi.org/10.5281/zenodo.24238737)

[Live site](https://priyanshi507.github.io/ers-lens/) · [Race forecasts](https://priyanshi507.github.io/ers-lens/forecasts.html) · [Rule checker](https://priyanshi507.github.io/ers-lens/rules.html) · [All findings](docs/findings.md) · [Research log](docs/research_log.md) · [Dataset](https://www.kaggle.com/datasets/zenithbyte/f1-2026-battery-clipping)

In 2026 almost half of an F1 car's power comes from a battery. The public data feed does not show it:
no charge, no deployment, no harvesting. Several tools now estimate it. ERS-Lens asks first what can be known at all, and
writes its predictions down before the data that tests them.

![The same hybrid car on the same road at almost the same speed, twice, with different battery use; and how much of the battery speed explains, car by car](docs/real_twins.png)

*A real hybrid, the same road twice, almost the same speed. Not the same battery.*

## Three results

**1. Speed alone cannot give you a hybrid's battery use.** Two F1 cars that both obey the rules can drive the same straight at exactly the same speed
while using battery energy that differs by up to 2.53 MJ, 63% of the 4 MJ window ([finding 1](docs/findings.md#1-a-cars-battery-state-cannot-be-recovered-from-speed-telemetry)).
Real road hybrids show the same. On battery alone, speed explains 0.91 of what the battery does; once the engine is used, 0.13. The pairs and five predictions were public before the 20 cars' batteries were opened; four held
([finding 16](docs/findings.md#16-real-twins-the-same-test-on-real-hybrid-cars)).

**2. The moment the electric power drops can be measured.** A car that fades at full throttle passes the same speed twice. Drag and engine power cancel, and only
the change in electric power is left. On simulated cars with known answers the estimate correlates 0.98 with the truth, with a mean error of 19.6 kW.
([finding 2](docs/findings.md#2-the-drop-in-electric-power-during-clipping-can-be-measured))

**3. A physics model can call a race before it starts, but not yet the size.** The question is whether most cars will lose speed at full throttle on the longest
straight. At Las Vegas and Abu Dhabi the call was public before the race; at Mexico City, before the race data was opened. It is right at 3 of 3 judged races,
too few to prove anything (Qatar's call, on the wrong stretch of track, was closed). On 16 earlier races it is right at 13 (12 when judged under the FIA's power-cut rule), where always saying yes gets 11. It gets the size wrong, often by a factor of two or more.
The 2027 season is forecast under a protocol fixed in advance.
([finding 8](docs/findings.md#8-strategy-lab-the-lap-time-optimal-strategy-clips), [live predictions](docs/findings.md#live-race-week-predictions))

## Tested against a real battery

Formula 1 publishes no battery data, so the method was tried blind on an electric car that does: two public recordings of a Tesla Model 3 at Laguna Seca. Energy per lap was estimated from
speed and four published numbers, sealed in a public commit, then compared with the battery's own reading.

![Battery energy of fourteen laps: the sealed estimate's 80% range against the car's own measurement](docs/blind_battery_laps.png)

Median error 6.7% on three laps, then 6.3% on eleven (10% allowed), and similar at F1's public feed quality. 13 of 14 laps fall inside the 80% range. The eleven are put in nearly
the right order (0.90); their average speed cannot do that (0.04). It is one road car, whose own two readings disagree by more than our error, and it works because the car is known.
([finding 15](docs/findings.md#15-a-blind-test-against-a-real-battery))

## In progress

**Where could a battery show?** If a rival's car were known exactly, where on each circuit would its charge be visible? Not settled: the first map broke
one FIA rule and the next two failed their predictions. Now all 20 are solved, and at each a battery below 1.5 MJ shows (seen, not predicted)
([finding 14](docs/findings.md#14-where-a-battery-could-show-an-observability-map-of-20-circuits)).

## Why you can check it

- **Predictions come first.** Each one is written in the [research log](docs/research_log.md) and pushed before its test. The failed ones stay in, beside the ones that held.
- **Mistakes are recorded, not removed.** The [limitations](docs/findings.md#limitations) list every fault found so far, what it changed and what was withdrawn.
- **Two solvers.** The main one is dynamic programming in C++, CUDA and JAX. A second one with a different method ([`whole_lap.py`](src/erslens/whole_lap.py)) checks its laps.
- **The text is tested.** Most numbers in the findings are recomputed from the result files, so a stale one fails the build.

## Try it

```bash
git clone https://github.com/Priyanshi507/ers-lens.git && cd ers-lens
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps

python scripts/identifiability_demo.py   # result 1: same speed, different battery
python scripts/energy_validate.py        # result 2: the estimator against known answers
```

Neither needs a GPU, a login or race data. More: [Reproduce](docs/findings.md#reproduce).

## How it fits together

```mermaid
flowchart LR
  A[Public timing data] --> B[Quality checks] --> C[What real cars did]
  R[FIA rules, race by race] --> S[Lap-time-optimal solver] --> P[Dated prediction]
  P --> V{Verdict after the race}
  C --> V
  V --> L[Research log and site]
```

| If you want | Look at |
| --- | --- |
| the physics and the solver | [`simulate.py`](src/erslens/simulate.py), [`optimal.py`](src/erslens/optimal.py), [`power_fall.py`](src/erslens/power_fall.py) |
| the solver as one GPU kernel | [`cuda_dp.py`](src/erslens/cuda_dp.py) and the [benchmark](docs/findings.md#performance-the-solver-on-a-free-gpu) |
| the pipeline that runs every race week | [`raceweek.yml`](.github/workflows/raceweek.yml), [`predictions/2026`](predictions/2026) |
| every hypothesis and its verdict on one page | [`experiment_index.md`](docs/experiment_index.md) |

## What it does not do

It does not estimate any real car's state of charge, and result 1 is the reason. The only Formula 1 battery data seen here is [30 percentages from one broadcast lap](docs/findings.md#8-strategy-lab-the-lap-time-optimal-strategy-clips). If you have
speed and battery data from any electric or hybrid race car, please [open an issue](https://github.com/Priyanshi507/ers-lens/issues): the same blind test takes one command. The model drives one simplified car per lap, with no traffic, tyres or Overtake mode.

## Related work, licence, contact

Closest work and how this differs: [related work](docs/findings.md#related-work). Code: MIT. Data derived from OpenF1 and Jolpica: CC BY-NC-SA 4.0, non-commercial.
Independent, not affiliated with Formula 1, the FIA or any team. Priyanshi Sharma, [github.com/Priyanshi507](https://github.com/Priyanshi507).
