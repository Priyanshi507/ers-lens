# Research log

## 2026-10-01: Energy estimation (Step 1)

**Goal.** Turn full-throttle speed loss into electric power and energy, the units the
FIA regulates.

**Attempt 1: fit each car's drag and ICE power, then integrate the power shortfall.**
Least squares on full-throttle acceleration between 210 and 285 km/h (above the
traction limit, below the MGU-K taper), assuming full deployment there.

Ablation on simulated cars (errors in fitted drag area / ICE power):

| Conditions                              | Drag area | ICE power |
|-----------------------------------------|-----------|-----------|
| Ideal car, perfect data                 | +3%       | +4%       |
| + 4 Hz sampling, whole-km/h rounding    | +11-19%   | +11-12%   |
| + two active-aero drag modes            | +25-34%   | +18%      |
| + realistic battery (partial deployment)| +200%     | +43-85%   |

Integral (kinetic-energy) form instead of differentiated speed fixed noise amplification
but not the last row. Quantile ("frontier") regression did not rescue it either.

**Why it fails: identifiability.** Speed only reveals net power. High drag with full
deployment produces the same trace as low drag with partial deployment, so no fitting
method can separate them from speed alone.

**Attempt 2: matched-speed differencing (adopted).** On a clipping lap the car passes
each speed twice at full throttle, before and after the peak. At equal speed, drag,
rolling resistance and ICE power cancel, leaving only the change in electric power:
swing = dKE (1/T_up + 1/T_down). Needs only mass, which the regulations fix.

Validation, 40 simulated cars (`scripts/energy_validate.py`): correlation 0.992 with
the true swing, mean absolute error 19.5 kW on a 328 kW mean, bias -4%, no false
positives on non-clipping cars, 64% of clipping laps measurable (band of at least
4 km/h needed). A 5% mass error shifts estimates by about 5%.

**Prediction stated before running on real data:** from Miami the FIA raised peak
super-clipping power from 250 to 350 kW, so if that applies in races the swing should
rise after Miami (`scripts/energy_real.py`).

## 2026-10-01 (later): Circuit effects and elevation

**Real-race result, level-ground assumption.** Swing did not rise after Miami (race
medians 193 vs 200 kW, permutation p = 0.49). Circuit differences (126-291 kW) dwarfed
the before/after difference.

**Normalising by available MGU-K power at the band speed** (taper values from config,
still marked VERIFY): Australia 0.81, China 0.82, Miami 0.83, Canada 0.84 of available
power withdrawn. Outliers were the two hilliest circuits, Austria 1.16 and Belgium 0.69
(Japan 0.60 on only 23 laps).

**Gravity does not cancel between the two passes** when they sit on different gradients.
Added each pass's elevation change to the energy balance, using the circuit elevation
profile from FastF1 position data (Z, tenths of a metre). Test: constant electric power
on a level-then-10%-uphill straight gives a false 65 kW swing assuming level ground and
-3.8 kW with the correction.

**Prediction stated before running:** the correction moves Austria down and Belgium up
toward the ~0.82 of the flat circuits. A fraction above 1 is physically possible (deploy
cut plus harvesting), so Austria may stay above 1 if harvesting is real.

## 2026-10-01: Step 2, milestone 1 (differentiable simulator)

Ported the lap simulator to JAX (`src/erslens/jaxsim.py`) with the energy strategy as an
open-loop command per 5 m of track and car parameters as differentiable inputs.

- Matches the NumPy simulator to machine precision (speed within 1e-14 m/s, battery
  energy within 1e-9 J, identical lap times).
- Gradients match central finite differences to 6 significant figures for drag area,
  ICE power and deployment efficiency. Strategy gradients are nonzero at 343 of 904
  points: those where changing deployment can change lap time.
- 771x faster per strategy than NumPy when batching 256 strategies on CPU.
- Sensitivities on the demo circuit: +0.01 drag area costs ~0.055 s/lap; +10 kW ICE
  power gains ~0.21 s/lap.

Next: calibrate the simulator's energy behaviour against the real measurements
(~82% of available MGU-K power withdrawn, ~5-7 s of clipping per straight).

## 2026-10-01: Step 2, milestone 2 (strategy fitting)

Inferring absolute battery state from speed is not identifiable (same trade-off as drag
vs deployment). Instead, fit an interpretable 3-parameter strategy per lap on the longest
straight: deployed fraction D of MGU-K cap, clip start s_c, harvest power H after it
(`src/erslens/straightfit.py`, BFGS through a JAX model including gravity).

- Recovery on synthetic laps with 4 Hz rounding and noise: D within 0.004, s_c within
  2 m, H within 1 kW; fit error equals the noise level (0.85 km/h).
- Compiled once per circuit: 0.07 s per lap.
- Dry run: two independent swing estimates agree (Spearman 0.78); a 250 to 350 kW change
  in harvest power is detected.
- Sensitivity: +/-5% ICE power or +/-10% drag shifts swing by only 2-5 kW but total
  energy used by 180-250 kJ. Swing is trustworthy; absolute energy depends on assumptions.

Prediction stated before running on real data: if the Miami increase in peak
super-clipping power (250 to 350 kW) applies in races, fitted H rises after Miami.

## 2026-10-01 (later): Milestone 2 failed its checks on real data; fixed

First real run (7 races) failed two built-in checks:
- **Sensitivity not smooth:** both +5% and -5% ICE power lowered fitted H by 110-150 kW
  (all perturbations lowered it by 110-265 kW). The clip point makes the loss multi-modal
  (late clip + strong harvest vs early clip + gentle harvest), and BFGS found the nearest
  valley. H results from that run are not interpretable.
- **Sampling bug:** fits required full throttle from the straight's first point; race laps
  often reach it later, so China kept 9 of 255 clean laps and Spa 53.
- Spa misfit (rmse 7.9 km/h, H = 0): the 3-parameter model does not describe Kemmel.

Fixes: profile over candidate clip points (19 coarse + 9 fine), with D and H fitted by
BFGS at each one; start each fit at the lap's first full-throttle sample (zero-weighted
padding keeps one compilation per circuit). Clip points fitting within 10% of the best
give an uncertainty range. Recovery holds (D within 0.01, clip within 7 m, H within 3 kW),
sensitivity is now symmetric (ICE +/-5% moves H -24/+24 kW, swing -11/+11 kW), 0.47 s/lap.

## 2026-10-02: Regulation taper, ramp model, model comparison

- Replaced the linear 290-355 km/h taper with the reported regulation formula, in one
  shared function (`physics.mguk_cap_kmh`) used by both simulators and the fitter:
  1800 - 5v kW below 340 km/h (capped at 350), 6900 - 20v between 340 and 345, zero above.
  Previously three separate copies held the wrong formula.
- Added a ramp-limited clipping model (power reduction at most 50 kW/s, VERIFY).
- Model discrimination: on step-generated laps the step model wins 100% of the time; on
  ramp-generated laps the ramp model wins 92%.
- Swing redefined as the realised power change (pre-clip power, read 40 m before the
  switch, minus power at the end of the run). On matching synthetic data: step fit bias
  +1 kW, Spearman 0.98 with the independent estimator; ramp fit bias +3 kW, Spearman 0.89.
  A ramp model on step data gives meaningless swings: model choice matters.

Rule stated before the real run: ramp preferred if lower median fit error on >= 5 of 7
circuits.

## 2026-10-02: Identifiability result (core contribution)

On a full-throttle straight, m dv/dt = (P_ice + P_e)/v - 0.5 rho CdA v^2 - crr m g.
The substitution P_ice -> P_ice + a, CdA -> CdA + delta, P_e(t) -> P_e(t) - a +
0.5 rho delta v(t)^3 leaves the dynamics, and hence the speed trace, exactly unchanged
while changing battery energy used. Electric power is identifiable from speed only up to
a function of speed; differences at matched speeds cancel any such function, so the
matched-speed estimator recovers exactly the identifiable part.

Demonstration (`scripts/identifiability_demo.py`): speeds equal to 1e-14 m/s, 100% of
4 Hz rounded telemetry rows identical, matched-speed swing identical (264.3 kW) for every
alternative. Restricting alternatives to regulation-legal deployment at every instant
(<= speed-dependent cap, >= -350 kW), battery energy on one straight still spans:
ICE +/-10%, drag +/-20%: 2.53 MJ; +/-5%/+/-10%: 1.65 MJ; +/-2%/+/-5%: 0.76 MJ
(4 MJ battery window). Absolute battery state is not recoverable from speed telemetry
without stronger information than plausible priors on car parameters.

## 2026-10-02: Regulation check

The MGU-K taper formula used since the regulation-taper update (1800 - 5v kW below
340 km/h, 6900 - 20v kW at or above 340 km/h) is confirmed in official FIA text: 2026
Formula 1 Power Unit Technical Regulations, Issue 6 (29 March 2024), which shows the
revision from earlier values (1850 - 5v; a flat 150 kW above 340 km/h). The newest
Section C edition (Issue 12, 10 June 2025) could not be read as far as Article C5, so
later changes are not excluded. The 50 kW/s ramp limit remains secondary-source only.

## 2026-10-02: ML experiment, predictions recorded before any training run

Question: does a neural network that appears to learn battery energy from telemetry
learn physics, or a property of its training simulator?

Design: synthetic full-throttle straights (240 points, 5 m apart; speed observed with
0.8 km/h noise, rounded to whole km/h). Target: battery energy used on the straight (MJ).
Factor 1, cars: identical (nominal) vs varied (ICE +/-10%, drag area +/-20%, mass 768-838 kg).
Factor 2, strategies: simple (deploy fraction D of the cap until clip point s_c, then
harvest H) vs flexible (random smooth profiles within the regulation limits).
E1 identical/simple, E2 identical/flexible, E3 varied/simple, E4 varied/flexible;
T1 trains on E2 and tests on E4. Model: MLP with a Gaussian output (mean and standard
deviation), trained by negative log-likelihood. Metric: RMSE in MJ, plus coverage of
the 90% predictive interval.

Predictions:
P1. E1 and E2 (identical cars): RMSE below 0.10 MJ.
P2. E4 (varied cars, flexible strategies): RMSE at least 5x E2's and at least 0.30 MJ.
P3. E3 (varied cars, simple strategies): RMSE at most half of E4's; the restricted
    strategy family makes battery energy look learnable.
P4. T1 (trained on identical cars): RMSE at least 3x E2's, and 90% intervals cover the
    truth on fewer than 70% of laps (overconfident under car variation).
P5. In-distribution (E1-E4): 90% interval coverage between 85% and 95%; mean predicted
    standard deviation in E4 at least 3x that in E2.

Amendment before any training run: generated samples are filtered for realism in every
regime (|energy| <= 4 MJ, the battery window; speed >= 180 km/h). Checking target ranges
showed energy varies twice as much under flexible strategies (sd 1.80 MJ) as simple ones
(0.88 MJ), so comparing E3 and E4 RMSE directly would confound identifiability with target
variance. P3 is replaced by:
P3'. The increase in RMSE caused by car variation is at least twice as large for flexible
     strategies as for simple ones: (E4 / E2) >= 2 x (E3 / E1).

## 2026-10-02: ML experiment results

| Run | RMSE (MJ) | 90% coverage | Mean predicted sd (MJ) |
| --- | --- | --- | --- |
| E1 identical/simple | 0.008 | 88% | 0.007 |
| E2 identical/flexible | 0.016 | 90% | 0.017 |
| E3 varied/simple | 0.162 | 88% | 0.145 |
| E4 varied/flexible | 0.358 | 90% | 0.317 |
| T1 train E2, test E4 | 0.636 | 3% | 0.017 |

P1 held. P2 held (E4 = 22.6x E2). P3' NOT held (E4/E2 22.6 vs E3/E1 21.1): restricting
strategies to a 3-parameter family does not restore learnability; car variation, not
strategy flexibility, drives the ambiguity. Lesson: ratio criteria with near-zero
denominators (E1 = 0.008 MJ) are fragile; future criteria use absolute differences.
P4 held: trained on identical cars, the model is confidently wrong on varied cars
(predicted sd 0.017 MJ vs RMSE 0.636 MJ, 90% coverage 3%). P5 held: trained across car
variation, its uncertainty is calibrated (coverage 88-90%; sd 0.317 vs RMSE 0.358 in E4).

Single seed, one architecture. Next: 5 seeds and a capacity/data control for E4.

## 2026-10-03: Robustness and capacity control, predictions recorded before any run

Concern: the "flexible" strategies are themselves a restricted family (five smooth bumps
through tanh), so the network may extract car information from the family's structure.
For each test lap, the car-uncertainty ambiguity sigma_amb is computed: the standard
deviation of battery energy that would remain if speed revealed nothing about ICE power,
drag area or mass (first-order, uniform priors as in the generator).

R1. With 5 seeds, the verdicts of P1, P2, P4 and P5 are the same in every seed, and the
    seed-to-seed standard deviation of E4 RMSE is below 10% of its mean.
R2. E2 (identical cars): 4x training data and a 3x512 network reduce RMSE by at least 30%
    relative to the baseline (40k laps, 2x256).
R3. E4 (varied cars): the same changes reduce RMSE by less than 25%. If R2 and R3 both
    hold, the E4 error is information-limited, not model-limited.
R4. Baseline E4 RMSE divided by the mean sigma_amb lies between 0.3 and 0.9: the network
    resolves part, but not all, of the car-uncertainty ambiguity.

## 2026-10-03: Robustness results, a training bug, and a re-run

Results (5 seeds; capacity control 3 seeds): R1 HELD (verdicts identical in all seeds,
E4 seed sd 3.8% of mean). R2 HELD (E2 fell 43%, 0.0204 -> 0.0117 MJ). R3 HELD (E4 fell
11%, 0.3555 -> 0.3181 MJ). R4 HELD (0.355 / 0.635 = 0.56). Verdicts also hold for the
exact pre-registered configuration (160k laps, 3x512). Summary over seeds: E1 0.009,
E2 0.027, E3 0.159, E4 0.365, T1 0.633 MJ (T1 90% coverage 3-9%).

Anomaly: E2 with 40k laps and 3x512 gave 0.757 +/- 1.243 MJ; two seeds near 0.01 MJ and
one near 2.2 MJ, the error of an untrained network. Cause (diagnosed from the code, not
reproduced): if the validation loss becomes NaN, "v < best" is never true, so fit()
silently returned the randomly initialised weights; log-variance was unbounded above,
allowing exp() overflow. Fix: gradient clipping (global norm 1.0), log-variance bounded
in [-7, 4], and fit() raises an error if no finite validation loss occurs.

All ML experiments are re-run with the fixed training. Expectations recorded before the
re-run: no run diverges (E2 at 40k laps, 3x512 below 0.05 MJ in every seed), and every
verdict (P1, P2, P3', P4, P5, R1-R4) is unchanged.

## 2026-10-03: Re-run with stable training

No run diverged (E2 seed sd now about 0.0001 MJ). P1, P2, P4, P5 held; P3' not held.
R1 held (E4 seed sd 1.4% of mean). R2 NOT HELD: E2 fell 21% (0.0141 -> 0.0112 MJ), not
>= 30%. R3 held: E4 fell 10% (0.3492 -> 0.3133 MJ). R4 held: 0.349 / 0.635 = 0.55.
The expectation that every verdict would be unchanged was therefore wrong.

Lesson: the earlier R2 pass (43%) was partly an artefact of the training bug, which
inflated the E2 baseline (0.0204 vs 0.0141 MJ). With stable training, E2 is near the floor
set by whole-km/h rounding. The capacity contrast (21% vs 10%) is weaker than predicted,
so it does not by itself establish an information limit. What holds: at the largest
configuration, varied-car error remains 28x identical-car error (0.313 vs 0.011 MJ), and
the network resolves about half of the car ambiguity (ratio 0.55) at every scale.

## 2026-10-03: Lap time lost to clipping (method development)

Question for strategists: how much lap time does clipping cost? Method
(`src/erslens/laptime.py`): fit pre-clip power on full-throttle running below the speed
peak (electric power = d x regulation cap), for each ICE power (+/-10%), drag area
(+/-20%) and mass (+/-35 kg) on a grid; keep legal fits within 25% of the best residual;
simulate each admissible car without clipping from the start of the fit to the end of
full throttle; time loss = observed time minus counterfactual time.

Development on simulated laps (method choices made while looking at simulation results,
so these are development findings, not tests):
- First version started at the speed peak: biased low, because clipping starts before
  the peak. Changed to start where the fit starts.
- Apparent remaining bias (-0.07 s) was a validation error: truth was measured over the
  whole straight, the estimator over the telemetry span. Compared over the same span:
  median absolute error 0.023-0.033 s on a median loss of 0.72 s, bias -0.011 to +0.006 s,
  correlation 0.99-1.00 (2 seeds x 40 laps). 90th-percentile error 0.08-0.09 s.
- Within the d x cap model, the parameter-ambiguity range is only 2-3% of the estimate;
  noise dominates. Each lap's interval = parameter range +/- 0.09 s.
Contrast with Section 3: battery energy is ambiguous by up to 63% of the battery window,
but time lost to clipping is recoverable to about 5%, assuming pre-clip deployment
follows the shape of the regulation cap.

Predictions for real races, recorded before running:
L1. At every measurable circuit (>= 20 laps), median time lost per lap on the longest
    straight is between 0.05 and 0.50 s.
L2. Per-lap time loss correlates with the matched-speed power drop (Spearman >= 0.4).
L3. On real laps with loss > 0.05 s, the median parameter-ambiguity range is under 10%
    of the estimate.

## 2026-10-03: Lap-time loss, first real-data run and diagnosis

Validation (60 simulated laps): median abs error 0.033 s, 90th percentile 0.108 s.

Real races: plausible losses at four circuits (Australia 0.124, China 0.324, Miami 0.274,
Canada 0.251 s per lap), but two checks caught problems, so the pre-registered predictions
are recorded as not held: L1 (Austria 0.000 s, Belgium -0.127 s), L2 (Spearman 0.30 on
1,645 laps) and L3 (median ambiguity range 15.7%).

Root causes identified:
1. Austria: inconsistency with the Phase 2 detector, which bridges single-sample throttle
   noise (90-98%); the lap-time code did not, ending the full-throttle run before the speed
   peak (3.8% of laps flagged vs 82% by the detector).
2. Belgium: a negative loss is physically impossible, so the pre-clip model is invalid on
   Spa's long uphill straight, where counterfactual errors accumulate with distance.
3. Validation design: simulated laps shared the estimator's own assumptions (an "inverse
   crime"), so simulation accuracy overstated real-data accuracy. This mirrors the ML
   finding that in-model accuracy does not guarantee real-world validity.

Actions: one shared definition of full throttle across the project; laps with loss below
-0.09 s flagged as model failures and reported per circuit; validation on simulated laps
that deliberately violate the estimator's assumptions. Team comparisons are held back
until these are complete.

## 2026-10-03: Lap-time loss, first real-data run and diagnosis

Validation (60 simulated laps): median abs error 0.033 s, 90th percentile 0.108 s.

Real races: plausible losses at four circuits (Australia 0.124, China 0.324, Miami 0.274,
Canada 0.251 s per lap), but two checks caught problems, so the pre-registered predictions
are recorded as not held: L1 (Austria 0.000 s, Belgium -0.127 s), L2 (Spearman 0.30 on
1,645 laps) and L3 (median ambiguity range 15.7%).

Root causes identified:
1. Austria: the lap-time code defined full throttle differently from the Phase 2 detector
   (no single-sample noise bridging, first run rather than the run containing the peak,
   window stopping at the straight's end rather than 100 m beyond).
2. Belgium: a negative loss is physically impossible, so the pre-clip model is invalid on
   Spa's long uphill straight.
3. Validation design: simulated laps shared the estimator's own assumptions (an "inverse
   crime"), so simulation accuracy overstated real-data accuracy. This mirrors the ML
   finding that in-model accuracy does not guarantee real-world validity.

Fixes: full throttle now has one shared definition (src/erslens/throttle.py) used by the
detector and the lap-time code; laps with loss below -0.09 s are flagged as model failures,
and circuits with more than 20% failures are reported as "method not valid"; L1-L3 checks
after the fixes are printed as diagnostics, not tests.

Stress test outside the model family (scripts/laptime_stress.py, 20 laps per scenario):
in-model 0.028 s median error (interval covers 95%); constant pre-clip power 0.051 s, bias
+0.046 s (90%); gradual clipping 0.028 s (100%); 2% uphill 0.030 s (95%); all three
0.062 s, bias +0.062 s (80%). The elevation correction handles gradients; deployment shape
matters most; the method overestimates when its shape assumption is wrong. Realistic
accuracy is about +/-0.06 s per lap. Spa's failure is therefore not explained by gradient.

## 2026-10-03: Austria explained (survivorship bias); consistency check

Diagnostic (scripts/laptime_diagnose.py): in Austria the lap-time code sees the speed drop
on 72% of clean laps (detector: 82%), but returns no result on those laps: the method needs
at least 4 s of full-throttle running above 210 km/h before the speed peak to fit pre-clip
power, and Austria's short uphill straight provides less. The real-race script dropped
these laps silently, so its 3.2% "clipping share" came from the surviving, mostly
non-clipping laps: survivorship bias, not a measurement. The throttle-definition fix was
not the cause.

Fix: unmeasurable laps are recorded, not dropped; a circuit is reported only if >= 50% of
its clean laps are measurable, >= 20 laps are measured, and <= 20% are model failures.

Consistency against the detector's clipping duration (a better check than power drop
alone, since time lost depends on both the size and the duration of clipping), Spearman on
clipping laps: Miami 0.88, China 0.87, Canada 0.77, Australia 0.54.

## 2026-10-03: Lap-time loss, final run (chapter closed)

With unmeasurable laps recorded: Australia 0.133 s (IQR 0.077-0.210), China 0.331 s
(0.199-0.460), Miami 0.277 s (0.180-0.496), Canada 0.250 s (0.165-0.338) per lap; 96-99% of
clean laps measurable, failures 0-0.5%. Not reported: Austria (30% of 959 clean laps
measurable), Japan (32% of 50), Belgium (61% model failures). Team comparisons remain
exploratory. README updated with the 5-seed ML results and this finding.

## 2026-10-05: Optimal energy deployment ("Strategy Lab"), predictions recorded before any code

Question: what is the lap-time-optimal way to spend and recover electric energy on a 2026
race lap under the regulations, and does it clip?

Hypothesis: near top speed, aerodynamic drag absorbs power roughly as v^3, so a joule deployed
there buys little speed, and a joule harvested there costs little time (approximately
proportional to 1/v^3). The optimum should therefore cut electric power, or harvest, at the
end of long straights. On this view super-clipping is a feature of optimal energy management,
not a failure of it.

Problem. One steady-state race lap (mass at mid-race fuel load), car and limits from
configs/car_2026.yaml: MGU-K power cap with the FIA speed taper, 4 MJ state-of-charge window,
per-lap harvest limit, efficiencies, braking envelope. The decision is the electric power at
every track point (deploy or harvest, braking harvest included). Constraint: state of charge
at the end of the lap is at least its value at the start, so no strategy can win by draining
the battery. Objective: lap time. Tracks: the reference laps of the four reported circuits
(Australia, China, Miami, Canada); Canada is used for development.

Methods. M1, dynamic programming over state of charge (exact on its grid; the standard
method in hybrid-vehicle energy management). M2, gradient descent through the JAX simulator,
with the end-of-lap energy constraint as a penalty. M1 is the reference; M2 is the fast method.
Clipping on the longest straight is measured as in the real-data analysis: electric power at the
speed peak relative to its mean over the full-throttle running before the peak.

Predictions:
S1. For the nominal car at each of the four circuits, the optimal strategy clips on the
    longest straight: electric power at the speed peak is at most 50% of its pre-peak mean.
S2. S1 holds for at least 80% of cars in the legal parameter sweep (ICE power +/-10%, drag
    area +/-20%, mass +/-35 kg; at least 27 cars) at every circuit.
S3. With the MGU-K speed taper removed (cap 350 kW at all speeds, everything else unchanged),
    the optimum still clips on the longest straight at at least 3 of the 4 circuits. If S3
    fails, clipping is explained by the regulation taper, not by energy economics.
S4. Electric energy is spent where it buys most time: the energy-weighted mean speed of
    deployment is at least 20 km/h below the distance-weighted mean speed of full-throttle
    running.
S5. The optimum beats the best tuned simple policy (flat-out, straights-only, and
    clip-at-end-of-straight, each tuned over its parameters) by less than 0.3 s per lap: most
    of the benefit is available to a simple rule.
S6. M1 and M2 agree: lap times within 0.02 s, and deployment profiles correlated at >= 0.9.
    If they disagree, no S1-S5 result is reported until the cause is found.
S7. Comparison with real cars (exploratory; the battery is not observable): the optimal
    speed-peak position on the longest straight, measured from the start of full throttle,
    lies within the interquartile range of observed speed-peak positions at at least 3 of the
    4 circuits. If it lies after the range, real cars clip earlier than the optimum, which is
    consistent with, but does not prove, energy-limited running.

Safeguards fixed now: optimizer correctness is tested on toy tracks with known optimal answers
before any circuit result is computed; results report the full sweep, not the best case; the
simple policies get the same tuning effort as described in S5, so the comparison is fair.

## 2026-10-07: Strategy Lab methods, status before any circuit result

M1 (dynamic programming) and M2 (gradient descent through the JAX simulator) built and tested
on toy tracks with known answers (free energy gives full deployment; no energy gives the
engine-only lap; strategies are energy-neutral and respect the harvest limit).

M2 from constant starting commands gets trapped in local optima on realistic tracks (2.6 s
behind M1 on the demo circuit). Causes found: hard battery limits have zero gradient (search now
relaxes them and penalizes leaving the window, with the real limits applied in the replay); a
pure penalty gives no reward for surplus energy (now an augmented Lagrangian with a learned
energy price); in corners a non-negative command has exactly zero gradient. M2 now starts from
the best tuned simple policy, which keeps it independent of M1.

S6 not met. Demo circuit lap times: M1 coarse grid 72.150 s, M1 fine grid 71.938 s, M1 fine
grid with finer power steps 72.063 s, M2 72.095 s. The DP does not converge monotonically under
grid refinement, so its lap times are currently uncertain by about 0.1-0.2 s, well above the
0.02 s agreement S6 requires. Per the pre-registration, no S1-S5 result is reported until the
cause is found.

## 2026-10-07: Method decision before any circuit result (deviation from the pre-registration)

DP convergence, demo circuit, harvest price fixed: refining only the speed grid stalls near
72.07 s because the charge grid then limits accuracy; refining both converges (speed 0.25 m/s
with 321 charge levels: 72.040 s; speed 0.125 m/s: 72.024 s, a change of 0.016 s), and the DP's
own predicted lap time then matches the simulator replay to within 0.002-0.017 s. The earlier
non-monotone results came from re-running the harvest-price bisection on each grid.

M2 does not reach the converged optimum: from the best tuned simple policy it reaches 72.095 s,
and longer or slower optimization makes it worse (72.130, 72.430, 73.031 s), so it is trapped
near its start, not short of iterations. S6 therefore fails, and the cause is identified: local
optima of gradient descent on a lap full of switches (deploy or harvest, accelerating or braking,
battery limits), which the DP avoids by searching every state.

Decision, made before any real-circuit result exists: all results use M1. Every M1 result
reports its own convergence check (predicted minus replayed lap time), and is not used if the
check exceeds 0.05 s. Nominal cars (S1, S3, S4, S5) use the fine grid (0.125 m/s, 321 levels);
the 27-car sweep (S2) uses 0.25 m/s with 161 levels, since S2 asks whether the optimum clips,
not for lap times to the hundredth. M2 is still run and its gap to M1 reported, so the failure
of S6 is shown on every circuit, not only the demo. Prediction thresholds are unchanged.

## 2026-10-07: Regulation check and prior work, before re-running (no corrected results exist yet)

Results committed at 73401ff stand as recorded. A check of published sources found three ways
the model's rules differ from the 2026 races:
1. Race harvest limit: the model uses 8.5 MJ per lap; the FIA confirmed 9 MJ in practice and the
   race at the opening events and Miami, with power to lower it to 7 MJ at some events. No
   source found for Canada: 9 MJ assumed, 8 MJ run as a sensitivity.
2. Superclip power (harvesting at full throttle): 250 kW before Miami, 350 kW from Miami (FIA
   statement). The model allowed up to the MGU-K cap at every race, so Australia and China
   were modelled with more harvesting power than the rules allowed.
3. From Miami, deployment is 350 kW in key acceleration zones and 250 kW elsewhere. The zones
   are not published; only the extreme case (250 kW everywhere) is run, as a bound.
Corrections live in configs/rules_2026_races.yaml with a source per value; car_2026.yaml is
unchanged so the committed results stay reproducible. The simulator gained superclip and
deployment caps whose defaults change nothing (tested). The corrected runs use the same
thresholds as S1-S7.

Context: the FIA's mid-season change explicitly targeted superclip duration (about 2-4 s per
lap). If the optimum clips under the corrected rules, the regulation is pushing cars away from
optimal energy use, which is why a rule was needed.

Prior work: time-optimal energy management of F1 hybrids is established (Ebbesen, Salazar,
Elbert, Bussi, Onder, IEEE TCST; Salazar et al., IEEE TCST 2017, analytical policy; van den
Eshof, de Vries, Salazar 2026, bang-bang optimal policy for energy-limited race cars). This work
does not claim the method. Its contributions are the 2026 rules (350 kW, 4 MJ window, speed
taper, no MGU-H), public data only with convergence checks, separating the taper's effect from
energy economics, and comparison with public telemetry. The bang-bang result suggests why S5
failed: the simple rule families deploy at a constant intermediate power, which a bang-bang
optimum does not; to be tested in the S5 diagnostic.

## 2026-10-10: Convergence rule enforced on every result; S5 and S7 diagnostics

Note on the log: the two entries titled "Lap-time loss, first real-data run and diagnosis"
(2026-10-03) are a draft and its revision; both are kept unedited.

The convergence rule (2026-10-07: an M1 result is not used if its DP prediction differs from its
simulator replay by more than 0.05 s) was enforced only for the four nominal runs. Applied to all
138 M1 results committed at 6e59c49, 6 fail: Miami rules_no_taper (0.099 s) and sweep cars
Australia i0d2m2, China i0d1m1, i1d1m2, i2d2m1, Miami i0d2m1 (0.055-0.173 s). Raising the DP
speed-grid ceiling was tested as a cause and ruled out (demo circuit, no taper: top speed
98.9 m/s, below the 101 m/s ceiling; raising it to 120 m/s changed the result by 0.006 s).

Decisions, made before any re-solve: the threshold lives in one place (erslens.strategy.
CONVERGED_S) and every verdict uses only converged results. A failing case is re-solved on
finer grids, (0.125 m/s, 321 levels), then (0.125, 641), then (0.0625, 321), stopping at the
first that converges; re-solves are appended as new rows and committed rows are never edited.
A case that never converges is excluded, listed in the verdicts, and counted against its
prediction (a sweep car as not clipping, a circuit as failing). With the 6 cases excluded on
that basis, verdicts are unchanged: S2 still holds (worst case China, 24 of 27 cars, 89%) and
S3 under the corrected rules is not held (2 of 4).

Diagnostics (exploratory, after the verdicts; scripts/strategy_diagnose.py):
- S7: part of the gap was the definition. Race laps reach full throttle later than the
  qualifying reference lap (runs 56-181 m shorter), which inflates the start-to-peak distance.
  Measured back from the braking point, which the corner fixes for both, real cars still reach
  their speed peak earlier than the optimum at every circuit: by 164 m (Australia), 132 m
  (China), 369 m (Miami) and 113 m (Canada), medians over 209-613 clipping laps per
  circuit. Real cars clip for longer than the optimum. Not causal: race laps include
  traffic, slipstream and overtake mode, and the battery is not observable.
- S5: the optimum is bang-bang. 96-99% of full-throttle points deploy at the MGU-K cap or at
  zero, although the optimizer could choose any level in 25 kW steps; this matches the
  bang-bang optimal policy of van den Eshof, de Vries and Salazar (2026). The simple rule
  families set one deployment level per lap; on the demo circuit the best was an intermediate
  275 kW. The levels chosen at the four real circuits were not stored, so they, and where on
  the lap the optimum gains its time, are computed with --tracks before any S5 explanation is
  claimed.

## 2026-10-15: The car model is too fast; calibrating it before anything is reported

Check (scripts/strategy_plausibility.py, after the final verdicts at 197f82b): at qualifying
fuel, charge-neutral, the optimum is faster than the real pole lap it was built from by 3.62 s
(Australia), 3.28 s (China), 2.22 s (Miami) and 2.58 s (Canada). Even the best simple rule
beats real pole at every circuit. A real qualifying lap may spend stored charge and the model
may not, so the model should be no faster than real pole. The car model is too generous.

Where (scripts/strategy_correlation.py): off full throttle the track is capped at the real
trace, so all of the gain is under full throttle, and 2.35-3.28 s of it is above 200 km/h
(0.11-0.35 s below). Top speeds roughly agree (model 338-340 km/h, real 327-343 km/h). The
model reaches high speed too quickly on every straight. The energy rules are respected (about
8 MJ deployed per lap, harvest at the 9 MJ limit), which leaves straight-mode drag (0.95, an
estimate) and ICE power at the wheels (400 kW, no drivetrain loss) as the untested inputs.

Consequence: every result so far used this car. The qualitative results (S1-S4, the bang-bang
optimum) may survive; the sizes of gaps (S5: 1.7-2.0 s, S7 distances) cannot be reported
until the car is calibrated.

Decisions, made before the calibration runs (scripts/calibrate_car.py):
- Fit two parameters, straight-mode CdA (0.95-1.45, step 0.10) and ICE wheel power
  (320-400 kW, step 20 kW), by grid search. Target: sum of squared time errors on every
  full-throttle run of at least 100 m of the four pole laps, optimum at qualifying fuel,
  coarse DP grid (0.5 m/s, 81 charge levels).
- Assumption, stated wherever the calibrated car is used: the pole lap is close to
  energy-optimal, because its real deployment is not observable.
- Check: leave one circuit out. The fit on three circuits is applied to the fourth; the
  calibration is accepted if every held-out lap error is within 0.5 s. If the best fit lies on
  the edge of the grid, the grid is widened before anything else.
- Then the Strategy Lab is re-run with the calibrated car, with the same predictions and
  thresholds, reported next to the original results. Nothing committed is edited.

## 2026-10-15 (later): First calibration grid; drag and power are not separately identifiable

First grid (6 CdA x 5 ICE powers, 120 coarse solves, results/calibration/grid.csv): the lowest
total squared run error, 1.86 s^2, is at CdA 1.05 and 320 kW ICE wheel power, against 7.27 s^2
for the current car (0.95, 400 kW). Leave one circuit out, the fit on three circuits lands
within 0.10 s (Australia), 0.39 s (China), 0.32 s (Miami) and 0.07 s (Canada) of the held-out
pole lap, against 2.2-3.2 s for the current car, which passes the 0.5 s criterion. But the
best point is on the edge of the grid (320 kW), so by the rule logged earlier the grid is
widened before the fit is used.

The error surface is a ridge, not a bowl. The best power for each drag value: CdA 1.05 at
320 kW (1.86 s^2), 1.15 at 340 kW (1.99), 1.25 at 360 kW (2.15), 1.35 at 400 kW (2.33). Pole
lap times fix a combination of drag and wheel power, not each one. More drag with more power
gives the same lap as less of both.

Decisions, made before the widened grid and before any Strategy Lab re-run:
- Widen the grid to CdA 0.95-1.15 in steps of 0.05 and ICE wheel power 280-340 kW in steps
  of 10 kW. The calibrated car is the lowest-error point over the combined grid, accepted if
  it is not on the grid edge and every leave-one-out lap error is within 0.5 s.
- Because the split along the ridge cannot be measured, the Strategy Lab is re-run at two
  cars: the calibrated car, and a high-drag car on the ridge, CdA 1.35 with its best power
  from the first grid (400 kW). A result is reported as robust only if its verdict is the
  same for both cars; otherwise both are reported and the dependence is stated.

## 2026-10-17: Widened calibration grid; the acceptance rule is not met, and why

Widened grid (CdA 0.95-1.15 by 0.05, ICE wheel power 280-340 kW by 10 kW; 116 more coarse
solves, results/calibration/grid.csv). The lowest total squared run error is now 1.79 s^2 at
CdA 0.95 and 300 kW, again on the grid edge. Along the ridge the error barely changes: best
power per drag value 0.95 at 300 kW (1.79), 1.00 at 310 (1.82), 1.05 at 320 (1.86), 1.10 at
330 (1.90), 1.15 at 340 (1.99), 1.25 at 360 (2.15), 1.35 at 400 (2.33).

Both parts of the acceptance rule logged on 2026-10-15 fail:
- The best point is on the grid edge (CdA 0.95).
- Leave one circuit out, two held-out laps are outside 0.5 s: China -0.73 s and Miami +0.61 s
  (Australia -0.15 s, Canada +0.34 s). On the first, coarser grid all four passed; with more
  points on the flat ridge the fit picks slightly different points each time.

Reading: the circuits disagree with each other by more than the fit can resolve. At any one
ridge point the four lap errors spread by about 0.7 s (at CdA 1.05, 320 kW: China -0.39 s,
Miami +0.32 s). A single two-parameter car cannot match all four pole laps closer than that.
Likely causes, none tested: different teams set the four poles, wind and track grip differ,
and the pole laps need not be energy-optimal. Widening the grid again would chase a minimum
that the data do not determine, so the grid is not widened further.

Decisions, made before any Strategy Lab re-run:
- The calibration is reported as failing the rule as written, with the reason above. The
  calibration uncertainty is stated as about +/-0.7 s per lap (the between-circuit spread).
- Instead of one calibrated car, the Strategy Lab is re-run at both ends of the ridge, so the
  result shows what depends on the drag/power split:
  low-drag end, CdA 0.95 and 300 kW (configs/car_2026_cal_low.yaml), the lowest-error point;
  high-drag end, CdA 1.35 and 400 kW (configs/car_2026_cal_high.yaml), as logged on
  2026-10-15. Both reproduce real pole within about 0.7 s, against 2.2-3.6 s for the
  original car.
- Same predictions and thresholds as the 2026-10-05 entry. Stages run: nominal, no taper,
  the gradient method, simple rules, the legal-car sweep, and the corrected 2026 race rules.
  The starting-charge check is skipped (it changed laps by at most 0.17 s before).
- A verdict is called robust only if it is the same for the original car and both
  calibrated cars. Results go to results/strategy_cal_low and results/strategy_cal_high;
  results/strategy is not changed.

## 2026-10-18: The energy rules used so far were wrong; correction logged before any re-run

A re-check of the FIA's per-session recharge limits (sources in configs/rules_2026_races.yaml)
found two errors in the rules used since 2026-10-07:
1. Race limits. The model used 9 MJ per lap at every race. That is the limit with Overtake
   mode active; without it the limits were 8 MJ (Australia), 8.5 MJ (China), 8.5 MJ (Miami)
   and 8 MJ (Canada). The source cited for 9 MJ described the Overtake limit.
2. Qualifying limits. The calibration, plausibility and correlation scripts fit pole laps but
   applied the race rules. Qualifying limits were 7 MJ (Australia), 9 MJ (China), 8 MJ
   (Miami) and 6 MJ (Canada). The 2026-10-15 check found the optimum harvesting at its limit,
   so the model car had 1-3 MJ per lap more energy than the real car at three of the four
   pole laps. Part of "the model car is too fast" may be this, not drag or engine power.

Everything committed stands as recorded and is not edited. What it affects:
- Calibration (2026-10-15, 2026-10-17) and both calibrated cars: fitted under the wrong
  limits, so they are superseded once the re-run below exists.
- Strategy Lab corrected-rules stage (all three cars): the "rules" rows used 9 MJ. The
  existing "rules_h8" rows (8 MJ) are the correct limit for Australia and Canada; for China
  and Miami the correct 8.5 MJ lies between "rules_h8" and "rules". No verdict from this stage
  is reported until it is re-run.
- Unaffected: findings 1-6 in the README (they use no recharge limit), and every stage run
  with configs/car_2026.yaml alone (nominal, no taper, gradient, simple rules, sweep).

Fix: race limits corrected in place (git history keeps the old values); a qualifying limit per
event added; erslens.strategy.quali_rules applies it; the three pole-lap scripts use it and
take --out so earlier results are not overwritten. Overtake mode (+0.5 MJ while active) is
still not modelled; race values are without it.

Decisions, made before any re-run:
- Check first: strategy_plausibility.py with the qualifying limits. China's limit did not
  change, so China must reproduce its 2026-10-15 value (optimum 3.28 s faster than pole); any
  other value means a code error, and nothing else runs until it is found.
- Re-run the calibration grid with the qualifying limits, same points as before (both grids),
  into results/calibration_q. Same fit target and the same acceptance rule as 2026-10-15
  (best point not on the grid edge, every leave-one-out lap within 0.5 s). If the best point
  is on an edge, the grid is widened once in that direction, and the result is reported
  whichever way it falls.
- Then the Strategy Lab is re-run at both ends of the new ridge with the corrected race rules,
  same predictions and thresholds, into new folders. A verdict is called robust only if it is
  the same for the original car and both new calibrated cars.

## 2026-10-19: Plausibility check with the qualifying limits passes; the energy error was small

Before the patch was applied, the --refine pass and strategy_evaluate.py finished for both
2026-10-17 calibrated cars (results/strategy_cal_low, results/strategy_cal_high). Those cars
were fitted under the wrong limits, so their verdicts are kept as a record and not reported.

Check (scripts/strategy_plausibility.py --out results/strategy_q): China, whose limit did not
change, reproduces its 2026-10-15 value exactly (optimum 88.780 s, -3.284 s), so the code
change did nothing else. With the qualifying limits the optimum is slower by 0.131 s
(Australia, 7 MJ), 0.075 s (Miami, 8 MJ) and 0.629 s (Canada, 6 MJ), as expected from a smaller
feasible set. It is still faster than real pole at every circuit, by 3.484 s, 3.284 s,
2.140 s and 1.946 s.

Reading: the wrong recharge limits explain at most 0.63 s of the 2-3.5 s gap, and under 0.15 s
at three circuits. The rest still points at drag and ICE wheel power, as on 2026-10-15. The
calibration is re-run as logged on 2026-10-18, into results/calibration_q, with the same grid
points and acceptance rule.

## 2026-10-20: Noise in the coarse calibration solves; a check added while the grid runs

Written while the widened part of results/calibration_q is still running. The first grid has
finished (best point CdA 1.05, 320 kW, 1.71 s^2, on the grid edge, so the widened part runs
as logged). Some coarse-grid lap errors are not monotone in ICE power, which they should be:
Canada at CdA 1.05 gives +1.170 s at 300 kW, +0.062 s at 310 kW and +0.586 s at 320 kW, and
at CdA 1.10 +1.421 s, +0.312 s and +0.857 s. Calibration solves use the coarse DP grid
(0.5 m/s, 81 charge levels) and, unlike the Strategy Lab, have no convergence check, so
errors of this size may be solver noise rather than physics. That could also explain why the
leave-one-out picks moved between grids on 2026-10-17.

Decision, made before the final calibration report: after the grid finishes, the best point
for each CdA and the leave-one-out picks are re-solved on the fine grid (0.125 m/s, 321 charge
levels). The calibration is judged on the fine-grid errors, with the same acceptance rule. The
coarse-grid report is kept next to it.

## 2026-10-20 (later): Coarse calibration under qualifying limits; fine-grid check next

Coarse grid finished (results/calibration_q, 236 points, qualifying limits). Lowest total
squared run error 1.66 s^2 at CdA 1.00 and 310 kW, not on the grid edge. The ridge is flatter
than under the race limits: best power per drag value 0.95 at 300 kW (1.67), 1.00 at 310
(1.66), 1.05 at 320 (1.71), 1.10 at 340 (1.75), 1.15 at 360 (1.86), 1.25 at 380 (1.90), 1.35 at
400 (1.97). Leave one circuit out: Australia -0.199 s, China -1.071 s, Miami +0.820 s, Canada
+0.918 s, so three of four held-out laps are outside 0.5 s and the rule fails on the coarse
grid. Not judged yet: per the entry above, the verdict uses the fine-grid re-solve
(scripts/calibrate_fine.py, candidates taken from the coarse grid only, results in
results/calibration_q/fine.csv and fine.md).

## 2026-10-22: Fine-grid calibration fails the acceptance rule; the circuits disagree

Fine-grid re-solve of the 11 coarse-grid candidates (scripts/calibrate_fine.py,
results/calibration_q/fine.md). Lowest total squared run error 1.60 s^2 at CdA 1.00 and
310 kW, not the lowest or highest candidate drag. The ridge stays flat: 1.60-2.10 s^2 from
CdA 0.95 to 1.45. Fine and coarse totals differ by up to 0.24 s^2, which moves the ranking
along the ridge but does not remove it. Two candidates miss the 0.05 s convergence rule
(0.95/300 kW at Australia, 0.092 s; 1.15/360 kW at Australia, 0.064 s); all others converge.

Leave one circuit out on the fine grid, all four held-out laps are outside 0.5 s: Australia
-0.561 s (fit 0.95/300 kW, the non-converged Australia solve, so uncertain by about 0.09 s),
China -0.642 s, Miami +0.552 s, Canada +0.717 s (all converged). The rule fails on three
converged held-out laps whatever the Australia value is, so the calibration fails as written.

Reading: the coarse-grid noise logged on 2026-10-20 was real but was not the cause. The
circuits disagree with each other. At every candidate China's model lap is faster than
real (-0.30 to -1.28 s); it is closest at 0.95/290 kW and 1.00/300 kW (-0.30 s) and among
the furthest at CdA 1.15-1.35 (-1.21 to -1.23 s). Miami and Canada go the other way. At the
low-drag candidates 0.95/290, 0.95/300, 1.00/300, 1.00/310 and 1.05/320 kW they are slower
than real (+0.13 to +0.72 s); at 1.15/360, 1.25/380 and 1.35/400 kW they are close to real
(-0.21 to +0.18 s). So the circuits prefer different points on the ridge,
not one point with scatter. Possible causes, none tested: different teams set the four poles,
wind and grip, pole laps that are not energy-optimal, and speed-dependent physics the model
lacks (the two circuits that prefer more drag are the ones with the longest full-throttle
running). This is recorded as an observation only.

Decisions, made before any Strategy Lab run with these cars:
- The calibration is reported as failing the acceptance rule, with a between-circuit
  uncertainty of about +/-0.7 s per lap, as on 2026-10-17.
- The Strategy Lab is re-run at both ends of the new ridge, with the corrected race rules
  (configs/rules_2026_races.yaml as of 2026-10-18): the lowest-error fine point, CdA 1.00 and
  310 kW (configs/car_2026_q_low.yaml), and the same high-drag point as before, CdA 1.35 and
  400 kW (configs/car_2026_q_high.yaml, fine error 2.02 s^2, converged), so the high end stays
  comparable with the 2026-10-17 runs.
- Same stages, predictions and thresholds as the 2026-10-17 entry (starting-charge check
  skipped), then --refine for results that fail the convergence rule, into
  results/strategy_q_low and results/strategy_q_high. A verdict is called robust only if it is
  the same for the original car and both new calibrated cars.
- The 2026-10-17 cars' runs (results/strategy_cal_low, results/strategy_cal_high) stay as a
  record of cars fitted under the wrong limits and are not used for any verdict.

## 2026-10-28: Strategy Lab at both ends of the new ridge; which verdicts are robust

Both runs finished as logged on 2026-10-22: results/strategy_q_low (CdA 1.00, 310 kW) and
results/strategy_q_high (CdA 1.35, 400 kW), with --refine. Convergence rule: low end 129 of
130 M1 results (5 after refinement; China sweep i2d0m0 excluded), high end 128 of 130 (2 after
refinement; China sweep i1d0m0 and China rules_no_taper excluded). No verdict below depends on
the excluded results: the high-end S2 fails on Australia (18 of 27), where nothing is
excluded, and the high-end S3 under race rules is at most 2 of 4 even if China clips.

Same stages, predictions and thresholds as 2026-10-05. Original car from results/strategy.

| Prediction | Original car | Low end | High end | Robust? |
|---|---|---|---|---|
| S1 nominal optimum clips | held | held | held | yes, held |
| S2 clips in >= 80% of sweep cars | held (93-100%) | held (81-100%) | not held (Australia 67%) | no |
| S3 still clips without the taper | held (3 of 4) | held (4 of 4) | held (3 of 4) | yes, held |
| S4 deployment >= 20 km/h below full-throttle speed | held (26-36) | held (21-31) | not held (16-24) | no |
| S5 optimum within 0.3 s of best simple rule | not held (1.67-2.03 s) | not held (2.82-3.67 s) | not held (2.17-2.67 s) | yes, not held |
| S6 M1 and M2 agree | not held | not held | not held | yes, not held (cause logged 2026-10-07) |
| S7 peak position inside observed IQR | 0 of 4 | 0 of 4 | 0 of 4 | yes, not held |

S7 detail: in all three cars the optimal speed peak lies after the observed range at
Australia, China and Miami. At Canada it lies after the range for the original and high-end
cars (715 m, 610 m) and before it for the low-end car (510 m; IQR 521-584 m).

Per-race 2026 rules (limits as corrected on 2026-10-18), new cars only:

| Prediction | Low end | High end |
|---|---|---|
| S1 | held | held |
| S3 | held (4 of 4) | not held (1 of 4, China excluded) |
| S4 | held (21-30 km/h) | not held (16-25 km/h) |

The original car's per-race rows in results/strategy were run with the old 9 MJ limits
(2026-10-18 entry), so they cannot be used here. S3 and S4 under race rules already differ
between the two ends, so they are not robust whatever the original car gives. Only S1 under
race rules still waits on the original car.

Reading: at every point tested, the optimal strategy clips on the longest straight, and with
the car-file energy limit it still clips without the MGU-K taper. How widespread clipping is
across legal cars (S2), and how far below full-throttle speed energy is spent (S4), depend on
the drag/power split: the high-drag, high-power end clips less and deploys closer to top speed.
Under the per-race limits the high-drag end clips without the taper at only one circuit, so
"clipping is not just the taper" is robust only with the car-file limit. Why the high-drag end
behaves this way is not tested. The negative results (S5, S6, S7) hold for every car.

Decisions, made before the run below:
- Re-run the original car's per-race rules stage with the 2026-10-18 limits into
  results/strategy_rules_q, starting from a copy of its other rows (unaffected by the
  correction, per 2026-10-18), then --refine and strategy_evaluate.py. The copied verdicts
  (S1-S7) must reproduce results/strategy/verdicts.md exactly; any difference is a code error
  and nothing is reported until it is found.
- strategy_evaluate.py no longer says the per-race rules were "logged 2026-10-07"; the label now
  points to this log. Output only; no numbers change.
- Nothing above is reported as a finding until that run is in.

## 2026-10-28 (later): Original car under the corrected per-race rules; final robustness verdicts

Run as logged above (results/strategy_rules_q: the original car's other rows copied from
results/strategy, then --rules with the 2026-10-18 limits, then --refine). Check passed: the
copied verdicts S1-S7 are identical to results/strategy/verdicts.md, so the copy and the code
are unchanged. All 14 new per-race results converge (largest gap 0.015 s); none needed
refinement.

Original car, per-race rules: S1 held (clip ratio 0.00 at all four circuits), S3 held (3 of 4;
Australia 0.51 does not clip, just over the 0.50 threshold), S4 held (26-35 km/h). Under the old
9 MJ rows S3 had been 2 of 4, so the correction moved this verdict.

Final verdicts under the per-race rules:

| Prediction | Original car | Low end | High end | Robust? |
|---|---|---|---|---|
| S1 | held | held | held | yes, held |
| S3 | held (3 of 4) | held (4 of 4) | not held (1 of 4) | no |
| S4 | held (26-35 km/h) | held (21-30 km/h) | not held (16-25 km/h) | no |

Summary of the Strategy Lab, all three cars (this entry and the one above):
- Robust, held: the optimal strategy clips on the longest straight (S1), with the car-file
  limit and with the per-race limits; with the car-file limit it still clips without the
  MGU-K taper (S3).
- Robust, not held: the optimum beats the best tuned simple rule by 1.7-3.7 s, not under 0.3 s
  (S5); the gradient method does not reach the DP optimum (S6); the optimal speed peak is
  never inside the observed range, and lies after it at Australia, China and Miami for every
  car (S7, exploratory).
- Depends on the drag/power split, so not reported as a finding: clipping across the legal
  sweep (S2), the deployment speed gap (S4), and clipping without the taper under the per-race
  limits (S3). In each case the high-drag, high-power end is the one that fails.
These verdicts are what the Strategy Lab reports. The calibration itself failed its acceptance
rule (2026-10-22), so lap times from these cars carry the between-circuit uncertainty of about
+/-0.7 s per lap.

## 2026-10-29: Strategy Lab page; two diagnostics re-checked on all three cars (exploratory)

Added the Strategy Lab page to the Explorer (site/strategy.html, data from
scripts/export_strategy.py). The exporter recomputes every number from the saved optimal
profiles and stops if any of the 24 profiles (3 cars, 4 circuits, 2 energy limits) fails to
reproduce its runs.csv lap time and end-of-lap charge to 0.001 s and 0.001 MJ; all do. For the
original car it also reproduces the 2026-10-10 diagnostics (speed peak to braking point 290,
405, 200, 315 m; real medians from 209, 229, 464, 613 clipping laps; bang-bang shares), checked
in tests/test_export_strategy.py.

The two 2026-10-10 diagnostics were run on the original car only. Re-checked on all three cars,
after every verdict was recorded:
- Bang-bang: on every car and both energy limits, 0.7-4.7% of full-throttle points sit between
  zero and the MGU-K cap, so 95-99% are at one or the other. Same result for every car.
- Speed peak to braking point against the middle half of real clipping laps (lined up at the
  braking point, as on 2026-10-10). Original car: shorter at all four circuits with either
  limit, as logged. Low-drag end: inside at Australia and China, shorter at Miami, longer at
  Canada (car-file limit); inside at China only with the per-race limits. High-drag end: inside
  at China and Canada (car-file limit), and also at Australia with the per-race limits; shorter
  at Miami. Only Miami is shorter for every car. "Real cars clip for longer than the optimum"
  (2026-10-10) is therefore a property of the original car, not a robust result; the README
  sentence is corrected.
- Battery at the speed peak: within 0.3 MJ of empty at Australia, Miami and Canada for every
  car, but 1.0-1.2 MJ at China, where the optimum still cuts power. At China the cut is a choice
  about where energy buys most time, not a shortage. Recorded as an observation only; not
  pre-registered and not tested.

## 2026-10-30: Out-of-sample test on every other 2026 race, predictions recorded before any data

Findings 3 and 6 used seven races (Australia, China, Japan, Miami, Canada, Austria, Belgium).
The reason for that choice was never recorded, and four other races had already happened
(Monaco, Barcelona, Britain, Hungary). A reader cannot rule out that the seven were picked
because they worked. So both findings are now tested on every 2026 race not yet analysed:
Monaco, Barcelona, Britain, Hungary, Netherlands, Italy, Spain (Madrid), Azerbaijan, Bahrain,
Singapore and the United States (11 races, all held before this entry). No data from these
races has been loaded for findings 3 or 6. Italy was used once before, for the held-out
deployment test in finding 7; that test does not involve the quantities below.

Everything is unchanged from the original runs: the detector, the quality checks, the
longest-interior-straight rule, the reporting rule for time lost (at least 20 measured laps,
at most 20% model failures, at least 50% of clean laps measurable), and the car parameters.
Results go to new folders (results/multi_season, results/laptime_season); the committed
seven-race results are not edited. Every race run is listed with its outcome, including
races the method cannot measure.

Predictions:
E1. At every new race with at least 20 clean laps, at least 80% of clean laps clip by at
    least 3 km/h (the seven-race range was 82-98%).
E2. With all races, before against after the Miami changes, the normalised clipping share
    still shows no significant difference (exact permutation test, races as the unit,
    p >= 0.05), as in finding 3.
E3. At every new race that passes the reporting rule, the median time lost per lap is
    0.05-0.50 s (the range met by the four reported circuits).

No prediction is made about how many new races pass the reporting rule. A race failing E1 or
E3 is reported as a failure of the finding, not dropped. The README and the site are updated
only after the results are logged here.

## 2026-10-30 (later): First attempt at the season test could not download the new races

The first run stopped at Monaco: every FastF1 request for the new races failed (session info,
timing, car and position data), while the seven original races loaded from the local cache.
No new-race data was analysed. multi_race.py and laptime_real.py now record a race whose data
cannot be loaded in not_loaded.csv and continue with the others, instead of stopping the run.
A race in not_loaded.csv is a download failure, not a result, and is re-run before E1-E3 are
judged. Nothing about the analysis changed.

## 2026-10-30 (later): Why the downloads failed, and a second data source checked before use

The failures were not local: since about 15 October 2026 the F1 live-timing archive that FastF1
reads (livetiming.formula1.com/static) answers HTTP 401 without an F1 TV subscription (FastF1
issue #978, open, no fix). Confirmed here: that URL returns 401 while other sites load.

OpenF1 (api.openf1.org) serves its own recording of the same timing feed, free for 2023 onward.
erslens.openf1 rebuilds the ingest tables from it (selected with ERSLENS_SOURCE=openf1), following
FastF1's conventions: lap telemetry interpolated to the exact lap start and end, distance
integrated from speed as FastF1 does, position in tenths of a metre, the reference lap the
fastest qualifying lap not deleted by race control. Nothing in the analysis changes.

Check recorded before any OpenF1 run: the seven original races are re-run from OpenF1 into
results/source_check and compared with the committed FastF1 results (scripts/compare_sources.py).
OpenF1 is used for the season test only if, at every one of the seven races:
- clean laps within 10% of FastF1's count;
- share of laps clipping within 0.03, and normalised clipping share within 0.02;
- median speed lost within 1 km/h;
- share of measurable laps within 0.05, the same reporting decision, and, at reported races,
  median time lost within 0.02 s.
If any check fails, the cause is found before OpenF1 data is used, and the failure is logged here.

## 2026-10-30 (later): First source check ran on one race with broken lap data; fixed before re-running

The first OpenF1 run of the source check analysed only Australia: the shell passed the seven
race names as one argument, which FastF1 read as Australia. Australia gave 4 clean laps against
FastF1's 227, so the check failed as it should. Cause: OpenF1's lap table for the 2026
Australian race holds 45 of the race's laps (Jolpica times 1,003). Every other 2026 race has
a complete OpenF1 lap table (Jolpica and OpenF1 counts within 1% from China to Bahrain), the
pole lap is present in every OpenF1 qualifying table, and car data is complete, including
Australia's (31,180 samples for one driver).

Fix, made before any other OpenF1 result exists: when OpenF1's lap table holds less than 90%
of the laps Jolpica times, lap starts are rebuilt from Jolpica's lap times (lights-out from
OpenF1, then each driver's cumulative lap times; pit laps from Jolpica). This applies to
Australia only. Timeouts from OpenF1 are now retried. The comparison rule recorded above is
unchanged, and the source check is re-run on all seven races.

## 2026-10-30 (later): Source check result; OpenF1 used only with its own lap table

Result (results/source_check/comparison.md): 45 of 46 checks passed. At the six races where
OpenF1's own lap table was used (China, Japan, Miami, Canada, Austria, Belgium) every check
passed, most by a wide margin: clean laps within 2% (Austria 975 against 959, the rest within 3
laps), share of laps clipping within 0.015, normalised clipping share within 0.004, median speed
lost equal or 1 km/h apart, median time lost within 0.003 s at the three reported races, and the
same reporting decision at all six. The before/after comparison gives 34.2% against 34.2%,
p = 0.571 (FastF1: 34.7% against 34.1%, p = 0.51).

The one failure is Australia, the only race whose laps were rebuilt from Jolpica lap times:
148 clean laps against FastF1's 227 (35% fewer). Its other checks passed (clipping share 0.959
against 0.974, median time lost 0.115 against 0.133 s), so the laps that survive look right, but
the rebuild loses too many laps. The cause is not investigated here.

Decision, made before any data from the 11 new races is loaded, and a deviation from the rule
recorded above ("at every one of the seven races"): the Jolpica rebuild is removed. OpenF1 is
used only with its own lap table, the method that passed every check at all six races where it
was used. A race whose OpenF1 lap table holds less than 90% of the laps Jolpica times is listed
in not_loaded.csv and reported as not loaded. The probe of 2026-10-30 found complete OpenF1 lap
tables for every new race from Monaco to Bahrain; Singapore and the United States were not
reached by the probe and are checked by this rule when they run. E1-E3 are unchanged.

## 2026-10-31: Season test results; E1 and E3 not held

Run as logged (OpenF1, own lap tables; results/multi_season, results/laptime_season). All 11
new races loaded. Australia was not loaded (incomplete OpenF1 lap table), as the rule says.

| Race | Measured straight | Clean laps | Laps clipping >= 3 km/h | Share of straight clipping | Time lost per lap (median) |
| --- | --- | --- | --- | --- | --- |
| Monaco | 510 m | 960 | 4% | 1% | 0.00 s |
| Barcelona | 415 m | 633 | 5% | 0% | 0.00 s |
| Britain | 1535 m | 18 | (fewer than 20 clean laps) | | not reported |
| Hungary | 405 m | 0 | (no clean laps) | | not run |
| Netherlands | 675 m | 4 | (fewer than 20 clean laps) | | not reported |
| Italy | 1240 m | 539 | 54% | 5% | not reported (24% model failures) |
| Spain (Madrid) | 865 m | 636 | 92% | 19% | 0.04 s |
| Azerbaijan | 680 m | 582 | 1% | 0% | 0.00 s |
| Bahrain | 700 m | 510 | 23% | 6% | 0.00 s |
| Singapore | 590 m | 271 | 0% | 0% | 0.00 s |
| United States | 975 m | 700 | 93% | 32% | 0.06 s |

- E1 (at least 80% of clean laps clip at every new race with at least 20 clean laps): NOT HELD.
  It holds at 2 of 8 races (Spain 92%, United States 93%); the other six range from 0% to 54%.
- E2 (no significant before/after difference with all races): held as written, p = 0.121
  (35.0% of the straight before, 2 races; 16.7% after, 12 races). With FastF1's Australia added
  as a sensitivity check, p = 0.062, still held. Not informative: every race with almost no
  clipping is after Miami, so the comparison is confounded by circuit and says nothing about
  the rule changes.
- E3 (median time lost 0.05-0.50 s at every new race that passes the reporting rule): NOT
  HELD. It holds at 1 of 7 (United States 0.06 s); Spain is 0.04 s and the other five 0.00 s.

So finding 3 ("clipping is near-universal") and finding 6's range do not survive outside the
original seven races. The seven were not a fair sample of the calendar.

Exploratory, after the verdicts and not tested: the share of laps clipping rises with the
length of the measured straight (Spearman 0.84 over the 14 races with at least 20 clean laps).
Every measured straight of 850 m or more clips on at least 54% of laps (6 of 7 above 90%);
below 850 m only Japan (85%) and Austria (82%) clip widely. Several circuits' measured straight
is short because the method skips any straight that touches the start/finish line (lap distance
resets there), which at Baku, Bahrain and Barcelona is the main straight. This is consistent
with clipping being a long-straight effect, and with the method being unable to see it where
the longest straight crosses the line; it is not shown. Britain, Hungary and the Netherlands
lost almost every lap to the quality checks; the reasons were not examined.

README findings 3, 6 and 7 are updated with these results.

## 2026-10-31: Strategy Lab on GPU, step 1: benchmark plan and predictions, before any timing

Aim: find out how much faster the existing Strategy Lab runs on a GPU, with no change to the
solver, before building anything on top of it (whole-race strategy needs many more solves).
scripts/gpu_benchmark.py times, for the low-drag calibrated car (configs/car_2026_q_low.yaml)
at Australia, China, Miami and Canada:
- one backward pass of the dynamic program on the fine grid (0.125 m/s, 321 charge levels),
  after compilation, median of 3 runs;
- one complete solve_refined call, compilation included, exactly as the Strategy Lab runs it.
Tracks are the cached qualifying reference laps saved by scripts/export_tracks.py, so the GPU
machine (a free Kaggle notebook) solves the same circuits.

Checks, before any speed-up is reported:
- The CPU run reproduces the committed results/strategy_q_low/runs.csv nominal lap times to
  0.001 s (Australia 77.581, China 91.876, Miami 88.244, Canada 72.528 s), so the saved tracks
  are the ones every result used.
- GPU and CPU lap times agree to 0.001 s at every circuit. If not, no speed-up is reported until
  the cause is found.
- The solver runs in float64 throughout; the GPU model is recorded, because some GPUs (Kaggle's
  T4) run float64 at a small fraction of their float32 speed. The P100 is used where available.

Predictions (CPU: Apple M4 MacBook Air, JAX CPU backend):
G1. On the GPU, the fine-grid backward pass is at least 10 times faster than on the CPU at
    every circuit.
G2. A complete solve, compilation included, is at least 3 times faster on the GPU at every
    circuit (compilation and the many small host-side steps dilute the gain).
Whatever the numbers, they are reported, and step 2 (batching with vmap) is planned from them.

### 2026-10-31: CPU run on the M4, before any GPU timing

The track check passed. All four CPU lap times reproduce results/strategy_q_low/runs.csv to 0.001 s
(Australia 77.581, China 91.876, Miami 88.244, Canada 72.528 s), so the saved tracks are the ones
every Strategy Lab result used.

The backward-pass times are not consistent with each other, though. The grid is the same at every
circuit (grid_with depends only on the car), so the cost should scale with the number of track
points. Australia, China and Miami take 0.088-0.089 s per point; Canada takes 0.028 s per point, and
Australia's first call (0.065 s per point) was faster than its later runs. The likely cause is the
machine, not the solver: the M4 MacBook Air has no fan and slows down when hot, and other work on the
laptop competes for it. So cpu_m4.json is kept as recorded, and a second CPU run is added before any
GPU number is seen: backward pass only (--skip-solve), 5 repeats, on mains power, Low Power Mode off,
nothing else open, saved as cpu_m4_quiet.json. G1 is judged against both CPU files and both results
are reported; if they disagree on whether G1 held, that is stated. G2 uses cpu_m4.json, the only run
with full solves.

### 2026-10-31: GPU benchmark results and verdicts

GPU: the free Kaggle notebook offered only a Tesla T4 (no P100), JAX 0.11.2, one of its two GPUs
used. Lap times agree with the CPU to 0.001 s at all four circuits, so the speed-ups below count.

| Circuit | Backward pass: M4 first run / M4 quiet run / T4 | Speed-up vs first / quiet | Full solve: M4 / T4 | Speed-up |
|---|---|---|---|---|
| Australia | 92.1 / 29.0 / 12.6 s | 7.3x / 2.3x | 682 / 97 s | 7.1x |
| China | 95.0 / 34.9 / 13.4 s | 7.1x / 2.6x | 706 / 101 s | 7.0x |
| Miami | 93.5 / 37.0 / 13.3 s | 7.0x / 2.8x | 558 / 100 s | 5.6x |
| Canada | 24.3 / 29.8 / 10.8 s | 2.3x / 2.8x | 182 / 81 s | 2.3x |

G1 (backward pass at least 10x faster at every circuit): not held, against both CPU runs.
G2 (full solve at least 3x faster at every circuit): not held. It held at three circuits and failed
at Canada (2.3x). The three passes are also measured against the first CPU run, which the quiet run
shows was slowed about three times at those circuits, so they overstate the gain.

What the numbers show:
- On the T4 the backward pass costs the same per track point at every circuit (0.0121-0.0125 s) and
  repeats agree to within 1%, so the cost scales with track length as the code says it should.
- The first M4 run was slowed about 3x at Australia, China and Miami; the quiet run (0.028-0.035 s per
  point) matches the first run's Canada (0.028 s). Even the quiet run slowed as it went on, as a
  fanless laptop does when it warms up. Fair summary: a free T4 is 2.3-2.8x faster than the M4 for
  this solver, unchanged and in float64.
- A full solve takes about 7.5 backward passes' time on both machines, so the backward pass is the
  cost to cut; compilation is a small part.

Not yet known, and the next step: why the gain is small. One backward pass evaluates about 4.9e9
(state, command) pairs at Australia in 12.6 s on the T4, which by a rough count of the arithmetic
per pair is far below the T4's float64 peak. That suggests the time goes to memory traffic in the
interpolation (map_coordinates gathers) or to the per-point loop (lax.scan launching small kernels
1039 times), not to float64 arithmetic. This is a hypothesis to be checked with the JAX profiler
before any change to the solver.

### 2026-10-31: Correction, and what one solver step costs

The entry above guessed that the T4 runs this solver far below its float64 peak. That guess was
wrong. XLA's own cost analysis of one backward-pass step (scripts/step_cost.py, compiled on a CPU)
counts 0.83 GFLOP and 1.66-1.73 GB of memory traffic per step: 4.68 million (state, command) pairs,
about 180 floating-point operations and 370 bytes each, in 11-12 fused kernels. At the T4's peak
rates (254.4 GFLOP/s float64, 320 GB/s) that is at least 3.3 ms of arithmetic and 5.2-5.4 ms of
memory traffic per step, against 12.1 ms measured. So the T4 is already within a small factor of
both limits, and kernel launches (about 12 per step) are too few to matter. A GPU compile can fuse
differently, so step_cost.py is run on the T4 as well before anything is concluded.

What follows for the next steps, if the T4 numbers agree:
- A hand-written kernel that fuses the transition, the interpolation and the minimum (so the
  4.68 million intermediate values never go to memory) removes most of the memory traffic but
  cannot beat the float64 arithmetic floor: at best about 3.5x on the T4.
- Beyond that the arithmetic itself has to get cheaper. The T4 does 32 times more float32 than
  float64 work. Whether float32 keeps lap times within 0.001 s of the float64 results is a separate
  question, to be pre-registered and tested before any float32 result is used.

### 2026-10-31: The T4 compiles the step differently, so the correction above does not hold there

step_cost.py on the Kaggle T4 (results/gpu_benchmark/step_cost_t4.json): the GPU compiler fuses one
step into 3 kernels, not 11-12, and counts 0.455 GFLOP and 0.318 GB per step. At the T4's peak rates
that is at least 1.79 ms of float64 arithmetic and 0.99 ms of memory traffic, against 12.10 ms
measured: 15% and 8%. So on the T4 the step is not near either limit as XLA counts it, and the
conclusion of the entry above (written from the CPU compile) is withdrawn for the GPU. The CPU
counts do not carry over to the GPU; only counts from the device itself are used from here on.

The gap is not yet explained. XLA counts a float64 division or square root as one operation, but a
GPU computes each with a sequence of instructions, and the step has several divisions per pair, so
the true arithmetic floor is above 1.79 ms by an unknown factor. The interpolation also reads its
table at scattered addresses. To find which part the time goes to, step_cost.py --parts times the
transition, the interpolation and the whole step as separate compiled functions on the T4. No change
to the solver is made until that is known.

### 2026-10-31: Where one step's time goes on the T4

step_cost.py --parts on the T4 (Australia, each part compiled alone, median of 20):

| Part | Time |
|---|---|
| Transition (the physics step for every speed x charge x command) | 8.13 ms |
| Interpolation of the next point's values (4 gathers per pair) | 2.50 ms |
| Whole step, compiled alone | 13.66 ms |
| Whole step inside the solver's scan (benchmark) | 12.10 ms |

The transition is the biggest part: about 60% of the step, and alone it moves only about 150 MB
(0.5 ms at 320 GB/s), so its time is float64 arithmetic. The whole step costs more than its two
parts together (13.7 against 10.6 ms), so fusing them makes the step slower, not faster; one
possible reason is that the fused kernel recomputes the transition for each of the interpolation's
four corners. step_cost.py --hlo counts the per-pair operations in the T4's compiled step, which
shows directly whether work is repeated, before any change to the solver is designed.

### 2026-10-31: The T4's compiled step repeats nothing; next, float64 against float32 timing

step_cost.py --hlo on the T4: per (state, command) pair the compiled step has 1 division, 1 square
root, 4 gathers, and about 70 other float64 operations (20 multiplications, 13 additions,
7 subtractions, 10 minimums, 12 selects, ...). That is the same single division and square root as
the CPU compile, so no part of the physics is repeated in the compiled program, and the guess in the
entry above (the fused kernel recomputing the transition for each interpolation corner) is not
supported at this level. Code generation below the compiled program can still repeat work; this
count cannot see that.

Before any rewrite, one more measurement decides what limits the transition: the same parts timed in
float32 (step_cost.py --parts --dtype float32). If float64 throughput is the limit, float32 should
be many times faster on the T4, whose float32 rate is 32 times its float64 rate. These float32 runs
are for timing only; no float32 result is used until a separate pre-registered test shows that
float32 keeps the solver's lap times within 0.001 s of float64.

### 2026-10-31: float32 against float64 on the T4, and a layout test

step_cost.py --parts on the T4, float32 then float64 in the same session (Australia, median of 20):

| Part | float64 | float32 | float32 speed-up |
|---|---|---|---|
| Transition | 7.71 ms | 1.26 ms | 6.1x |
| Interpolation | 3.61 ms | 5.28 ms | 0.7x (slower) |
| Whole step | 13.12 ms | 8.42 ms | 1.6x |

- The transition is limited by float64 throughput: float32 runs it six times faster.
- The interpolation is not limited by arithmetic: float32 does not speed it up. The same float64
  interpolation measured 2.50 ms in an earlier session, so this part also varies by about 40%
  between sessions; its float32 slowdown may be partly that.
- So float32 alone would make the whole step only 1.6x faster, because the interpolation then
  dominates. Precision is not the first thing to change.
- In both precisions the whole step costs more than its parts together (13.1 against 11.3 ms;
  8.4 against 6.5 ms).

A likely reason the interpolation is slow: the solver's arrays are ordered (speed, charge, command),
with the command last, so neighbouring threads on the GPU hold different commands, land on
different speeds, and read table cells far apart in memory. Ordering them (speed, command, charge)
instead puts neighbouring charges side by side, which read neighbouring cells. The result is the
same: step_cost.py checks the two orders against each other on a value table that varies in both
speed and charge, and on the demo circuit the largest difference is exactly 0. Prediction, written
before the T4 run: with charge last the interpolation is faster on the T4, and so is the whole step.

### 2026-10-31: Charge-last order: the step is faster, the interpolation alone is not

step_cost.py on the T4, both orders in the same session (Australia, float64, median of 20):

| Part | Command last (vsu) | Charge last (vus) |
|---|---|---|
| Transition | 8.19 ms | 7.66 ms |
| Interpolation, alone | 2.12 ms | 3.89 ms |
| Whole step | 12.69 ms | 8.94 ms (1.42x faster) |

The largest difference between the two orders' step results on the T4 is exactly 0.

Against the prediction in the entry above: the whole step is faster with charge last (held), but
the interpolation run alone is slower, not faster (not held). So the gain does not come the way
the entry guessed. Run alone, the interpolation reads its coordinates from memory; inside the step
the GPU compiler fuses it with the transition, and that fused kernel is what the order speeds up.
Why the fused kernel gains is not yet shown.

Because the results are identical, the solver now uses charge last (optimal._transition, minimum
over axis 1). On the demo circuit (CPU) the backward pass's value checksum, the lap time, the DP's
own prediction and the harvest price are all bit-for-bit the same as before the change, and the
solver tests pass. step_cost.py keeps the old order as vsu, to measure against.

Prediction L1, written before the run: on the T4, with both orders run in one Kaggle session (the
old code from commit a34f1f8), the solver's backward pass with charge last is at least 1.3x faster
at every one of the four circuits, and the full solve gives the same lap times to 0.001 s.

### 2026-10-31: L1 held: the solver is 1.7x faster on the T4, results bit-for-bit the same

Both orders in one Kaggle session on the T4 (old code at commit a34f1f8, new at 6b52c27; median
of 3 backward passes; result in results/gpu_benchmark/t4_charge_last.json):

| Circuit | Backward pass old / new | Speed-up | Full solve old / new | Speed-up | Lap time |
|---|---|---|---|---|---|
| Australia | 12.44 / 7.50 s | 1.7x | 96 / 58 s | 1.7x | 77.581 s both |
| China | 13.34 / 7.66 s | 1.7x | 101 / 61 s | 1.7x | 91.876 s both |
| Miami | 13.34 / 7.62 s | 1.8x | 100 / 60 s | 1.7x | 88.244 s both |
| Canada | 10.77 / 6.17 s | 1.7x | 81 / 49 s | 1.7x | 72.528 s both |

L1 (at least 1.3x at every circuit, same lap times to 0.001 s): held. More than that, at every
circuit the backward pass's value checksum, the lap time, the DP's own prediction and the harvest
price are bit-for-bit equal to the first T4 run (kaggle_gpu.json), so the change is a pure speed-up.
The old code timed in this session matches the first T4 session to within 1%.

The gain inside the solver (1.7-1.8x) is larger than in the single step timed alone (1.42x); only
the solver's figure is used from here on. Against the quiet M4 run the T4 is now 3.9-4.9x faster,
but that M4 run used the old order; the M4 is timed again with the new code before any T4-against-M4
figure is quoted.

### 2026-10-31: On the M4 the new order may be slower; an A/B run decides

The M4 timed with the new (charge-last) code, set up as for the quiet run (cpu_m4_quiet_charge_last.json):
Australia 69.9, China 64.4, Miami 64.2, Canada 51.6 s per backward pass, about 0.060-0.067 s per
track point, against 0.028-0.035 s in the quiet run with the old order. Taken at face value the new
order is about twice as slow on the M4. On the 2-core x86 cloud machine used for development the
two orders took about the same time (demo circuit: 106 s old, 102 s new).

This cannot yet be told apart from the M4 itself: its first run was slowed about 3x by other load,
at 0.088 s per point. So both orders are timed again on the M4 in one sitting, alternating old, new,
old, new (Australia and Canada, 3 repeats each). If the new order is slower in both rounds, the
solver chooses the order by device: charge last on a GPU, command last on a CPU. The results are
bit-for-bit the same either way, so this changes speed only.

### 2026-10-31: A/B on the M4: the two orders run at the same speed

Old (a34f1f8) and new code on the M4 in one sitting, alternating, backward pass median of 3:

| Round | Australia old / new | Canada old / new |
|---|---|---|
| 1 | 27.85 / 27.91 s | 24.24 / 23.31 s |
| 2 | 31.07 / 29.81 s | 26.36 / 23.41 s |

The orders differ by less than the round-to-round spread, with the new one no slower in any pair.
So the slow run above (cpu_m4_quiet_charge_last.json, about 0.06 s per point) was the M4's state
at that time, not the order, and that file is not used for comparisons. The solver keeps one order
on every device; no per-device choice is needed.

With the same code on both, from the A/B rounds and the T4 run (t4_charge_last.json): Australia
27.9-29.8 s on the M4 against 7.50 s on the T4, Canada 23.3-23.4 s against 6.17 s, so a free T4
runs the solver's backward pass about 3.7-4.0x faster than the M4 at the two circuits timed both
ways. China and Miami were not in the A/B and are not quoted.

## 2026-11-01: Did the FIA's Miami fix change super-clipping? Same circuits, both rules

Question (the SSAC27 paper's title): from the Miami Grand Prix the FIA raised the peak power a
car may harvest while accelerating at full throttle (super-clipping) from 250 to 350 kW, aimed at
shortening super-clipping (sources in configs/rules_2026_races.yaml). The real races cannot
answer this on their own: each circuit ran under one rule, and the before/after comparison of
finding 3 is confounded by circuit (E2, 2026-10-31). So the Strategy Lab solves each circuit under
both caps with everything else equal: the event's race recharge limit, the same car, the same
track. Any difference is the rule's, by construction.

Design (scripts/fia_fix.py, results/fia_fix): Australia, China, Miami and Canada; the three cars
(original, low and high calibrated ends); caps 250 and 350 kW; for the original car also 150, 200,
300 and 450 kW, a dose-response sweep. 40 solves on the fine grid, run on the Kaggle T4. The
simulator now also returns superclip, the part of harvest taken while accelerating at full
throttle (tested: never above the cap or the total harvest, zero where the car is not
accelerating); the DP and every earlier result are unchanged by it (all 116 tests pass).
Measures per lap: lap time, energy harvested by super-clipping, total and longest continuous
super-clipping time, and the share of super-clipping time spent at the cap.

Seen before writing the predictions: one smoke test on the synthetic demo circuit with a coarse
grid that did not converge (not a result): with 350 kW the longest super-clipping stretch was
shorter (0.63 against 0.94 s) but super-clipping harvested more energy (2.42 against 1.87 MJ).

Predictions. Only solves that pass the convergence rule (CONVERGED_S, 0.05 s) count; a pair with
a failed solve counts against the prediction.
F1. Raising the cap from 250 to 350 kW never makes the optimal lap slower by more than 0.02 s,
    and makes it faster by less than 0.20 s, at all 12 (circuit, car) pairs.
F2. The longest continuous super-clipping stretch is shorter under 350 kW at at least 10 of the
    12 pairs (the effect the FIA intended).
F3. Super-clipping harvests more energy per lap under 350 kW at at least 10 of the 12 pairs: when
    full-throttle harvesting is allowed faster, the optimum moves harvesting there from braking
    and part throttle.
F4. Original car, caps 150 to 450 kW: super-clipping energy does not fall as the cap rises at any
    of the four circuits (no step down larger than 0.05 MJ).
No prediction is made about total super-clipping time. How these model results are compared with
the real laps is pre-registered separately, before that comparison is run.

### 2026-11-01: FIA-fix results: more energy by super-clipping, in less time; F1 and F2 not held

Run on the Kaggle T4 (results/fia_fix/runs.csv, profiles in results/fia_fix/profiles);
verdicts computed by scripts/fia_fix_verdicts.py. 38 of 40 solves pass the convergence rule;
the two that fail are Australia, low and high cars, at 350 kW (DP against replay 0.056 and
0.085 s). By the rule written before the run, those two pairs count against every prediction.

Per (circuit, car) pair, 250 kW against 350 kW:

| Pair | Lap gain | Longest stretch | Super-clip energy | Super-clip time |
|---|---|---|---|---|
| Australia original | 0.141 s | 2.74 -> 1.93 s | 4.76 -> 5.27 MJ | 20.7 -> 18.3 s |
| Australia low (failed) | 0.385 s | 4.38 -> 4.21 s | 6.20 -> 7.16 MJ | 26.2 -> 24.3 s |
| Australia high (failed) | 0.473 s | 2.76 -> 3.06 s | 5.31 -> 6.73 MJ | 22.2 -> 21.4 s |
| China original | 0.016 s | 0.57 -> 0.49 s | 1.47 -> 1.64 MJ | 7.2 -> 6.6 s |
| China low | 0.121 s | 1.73 -> 1.30 s | 3.91 -> 4.51 MJ | 17.6 -> 17.0 s |
| China high | 0.056 s | 0.88 -> 0.69 s | 1.93 -> 2.29 MJ | 8.9 -> 8.6 s |
| Miami original | 0.037 s | 1.36 -> 1.83 s | 2.59 -> 3.31 MJ | 13.6 -> 13.5 s |
| Miami low | 0.126 s | 2.41 -> 2.07 s | 4.76 -> 5.09 MJ | 21.2 -> 20.0 s |
| Miami high | 0.042 s | 1.47 -> 1.83 s | 3.10 -> 3.53 MJ | 14.1 -> 12.7 s |
| Canada original | 0.060 s | 2.36 -> 1.96 s | 2.89 -> 3.18 MJ | 12.9 -> 11.6 s |
| Canada low | 0.141 s | 2.87 -> 2.23 s | 4.17 -> 4.49 MJ | 17.8 -> 16.2 s |
| Canada high | 0.124 s | 2.31 -> 1.60 s | 3.28 -> 3.80 MJ | 13.9 -> 12.5 s |

- F1 (never slower by more than 0.02 s, faster by less than 0.20 s, all 12): NOT HELD, 10 of 12.
  No pair is slower. The two failures are the two failed solves, whose gains (0.39 and 0.47 s)
  are also above 0.20 s; on the ten others the gain is 0.016-0.141 s per lap (median 0.09 s).
- F2 (longest stretch shorter at 10 or more): NOT HELD, 8 of 12. It is longer under 350 kW for
  Miami's original and high cars (1.36 -> 1.83 and 1.47 -> 1.83 s) and Australia's high car (a
  failed solve); Australia's low car is shorter but its solve failed.
- F3 (more super-clipping energy at 10 or more): HELD, 10 of 12; the two failed solves also show
  more. On the ten, energy rises by 7-28% (median 13%).
- F4 (original car, energy never steps down by more than 0.05 MJ from 150 to 450 kW): HELD at all
  four circuits. The largest step down is China 300 -> 350 kW, 0.03 MJ. 450 kW gives the same
  result as 350 kW everywhere: the original car's MGU-K cannot harvest more than 350 kW, so a cap
  above that does nothing. For the low car (310 kW MGU-K) the real change is 250 -> 310 kW.

Exploratory, no prediction was made: total super-clipping time falls under 350 kW at all 12
pairs (by 0.5-11.5%, median 8.7% on the ten that converged), while its energy rises, so the mean
super-clipping power rises from 191-236 kW to 246-304 kW. In the model, the fix does what the FIA
wanted with time (less of it, in total and in most longest stretches) but makes super-clipping a
larger source of energy, not a smaller one. This is the optimal strategy under a simplified car,
not a measurement of real cars; whether real laps moved the same way is the next, separately
pre-registered, comparison. The two failed solves are re-run on finer grids (fia_fix.py --refine,
into refined.csv) as a robustness check; the verdicts above stay as written.

### 2026-11-01: Where the extra super-clipping happens (exploratory), and a correction

Correction to the entry above: the low car's super-clipping stops at 310 kW under the 350 kW cap
because that car's engine makes 310 kW at the wheels (ice_power_w, fitted to pole laps), and a car
cannot harvest more than its engine supplies; it is not the MGU-K. The original and high cars
reach 350 kW, the MGU-K limit, which is also why 450 kW gives the same result as 350 kW.

Exploratory, after the verdicts, no prediction (scripts/fia_fix_figures.py,
results/fia_fix/location_split.csv; the parts add up to each solve's total in runs.csv):
- Under 350 kW, super-clipping energy taken below 200 km/h rises at all 12 pairs.
- On each circuit's longest straight it falls at 9 of 12 (Australia original 0.51 -> 0.27 MJ,
  Canada original 0.46 -> 0.38 MJ). For the original car the late super-clipping on that straight
  starts later at all four circuits: Australia from 1,000 to 1,095 m into 1,260 m, China 1,250 to
  1,260 m into 1,325 m, Miami 1,130 to 1,175 m into 1,265 m, Canada 815 to 850 m into 1,025 m.
- This fits the MGU-K speed taper in the model: the MGU-K may harvest 350 kW only up to 290 km/h,
  300 kW at 300 km/h and 250 kW from 310 km/h. At straight-end speeds the 250 kW super-clipping cap
  hardly binds, so raising it frees harvesting mainly at corner exits and lower speeds.
So in the model the fix shortens and delays super-clipping at the end of the long straights, the
part spectators see, while more energy is taken in short bursts at lower speed, where the extra
100 kW can be used. docs/fia_fix_dose.png shows energy and time against the cap (original car);
docs/fia_fix_straight.png shows Canada's longest straight under both caps.

## 2026-11-01: Whole straights: re-cutting laps so no straight crosses the line

Open question from the season test (2026-10-31): clipping tracked the measured length of the
longest straight (Spearman 0.84), but that straight was found with avoid_boundary, which skips
any straight touching the start/finish line because lap distance resets there. At circuits whose
main straight crosses the line, the method measured a shorter straight, which alone could explain
low clipping (for example Bahrain 700 m, Azerbaijan 680 m, Barcelona 415 m in the season test).

Method (multi_race.py --rebase): each lap is re-cut at the slowest corner of the reference lap
(boundary_offset), which no straight crosses. New lap k runs from that corner in lap k to the
same corner in lap k+1, with distance and time carried across the line; it counts as a pit lap if
either source lap was. The reference track is rolled to start at the same corner, and the longest
straight is found as before. Detector, quality checks and thresholds are unchanged. Tested on the
synthetic demo circuit, whose 1,100 m main straight starts at the line: without re-cutting the
method finds 895 m, with it 1,095 m, and every re-cut lap clips as simulated.

Run: the same 18 races as the season test, same data source (OpenF1), output to
results/multi_rebased; the season-test results are not edited. Verdicts by
scripts/rebase_compare.py.

Predictions, before any re-cut real data is seen:
R1. At every race whose re-cut longest straight is at least 200 m longer than the season test's,
    with at least 20 clean laps in both runs, the share of clean laps clipping by 3 km/h or more
    is higher than in the season test.
R2. Among the 11 races new in the season test, with at least 20 clean laps after re-cutting, at
    least half have 80% or more of clean laps clipping (E1 held at 2 of 8 before).
R3. Over all races with at least 20 clean laps, Spearman's correlation between straight length
    and clip share is 0.7 or more: straight length still explains clipping once straights are
    measured whole.
If R1 and R2 hold, finding 3's season verdict was partly a measurement artefact and the README is
corrected; if not, the low clipping at those circuits is real.

### 2026-11-01: Whole-straights results; R1 and R3 held, R2 not held; a defect in the cut point

Run as written (results/multi_rebased, 16 races measured; Australia not loaded, as in the
season test; Britain has 18 clean laps and is reported but not used):
- R1 (higher clip share wherever the straight is 200 m or more longer): HELD, 3 of 3. Japan
  730 -> 2,030 m, 85% -> 96% of clean laps; Barcelona 415 -> 1,005 m, 5% -> 39%; Azerbaijan
  680 -> 1,980 m, 1% -> 97%. The Netherlands also lengthened (675 -> 885 m, 50% -> 67%) but had
  4 clean laps before, so it is outside R1.
- R2 (80% or more of clean laps clip at half or more of the 11 new races): NOT HELD, 3 of 10
  (Azerbaijan 97%, Spain 92%, United States 92%).
- R3 (Spearman straight length against clip share 0.7 or more): HELD, 0.80 over 16 races.
- Before against after Miami, normalised share: 33.2% (2 races) against 20.3% (14), permutation
  p = 0.150; still confounded by circuit.
So part of the season test's low clipping was a measurement artefact (Azerbaijan most of all),
and part is real (Monaco, Singapore, Hungary).

A defect found after these results, prompted by Bahrain's re-cut straight of only 760 m: the cut
point was the first point of the slowest corner. When that corner ends the main straight, the
straight still finishes at the lap boundary and is skipped, the very problem the re-cut was meant
to remove. Shown on the demo circuit: its 900 m straight ends at the 80 km/h corner and touched
the boundary. Fix: cut at the middle of the slowest corner (boundary_offset), and record for
every race the length of any straight still touching the boundary (skipped_straight_m, which
must be 0; tested). The verdicts above stay as written. The corrected run goes to
results/multi_rebased_mid and is reported as a correction, with no new predictions.

### 2026-11-01: Corrected whole-straights run: no race changes

results/multi_rebased_mid, cut at the middle of the slowest corner: skipped_straight_m is 0 at
all 17 measured races, and every race's measured straight is the same length as in the first
whole-straights run (Bahrain stays at 760 m, so Bahrain's short straight was not this defect;
760 m is what its reference lap gives, and why was not checked). Clip shares differ by at most
0.5 percentage points (Bahrain 40.0% -> 39.5%, Canada 97.9% -> 98.1%), from laps cut at a
slightly different point. R1, R2 and R3 come out the same: 3 of 3 held, 3 of 10 not held, 0.80
held. The defect was real (shown on the demo circuit) but affected no 2026 race. README finding 3
updated with the whole-straights result.

## 2026-11-01: Does the FIA-fix result hold on every circuit? Predictions C1-C3

The same-circuit experiment used four circuits. Here it is repeated on all 17 circuits of 2026
whose qualifying data loads, original car only, caps 250 and 350 kW (scripts/fia_fix.py --caps
250 350, results/fia_fix_calendar). Reference tracks for the 13 new circuits are built from
OpenF1 (export_tracks.py, which now keeps the four existing track files untouched). Race recharge
limits are sourced for Australia, China, Miami and Canada only (configs/rules_2026_races.yaml);
for the other 13 an assumed 8.5 MJ is used, the most common sourced race value, and every such
event is listed in results/fia_fix_calendar/assumptions.csv. Check before the verdicts: the four
original circuits must reproduce results/fia_fix to 0.001 s.

Predictions, a pair counting only when both solves pass the convergence rule:
C1. Super-clipping harvests more energy under 350 kW at 80% or more of the 17 circuits.
C2. Super-clipping energy below 200 km/h is higher under 350 kW at 80% or more of them.
C3. No circuit's optimal lap is slower by more than 0.02 s under 350 kW.
No prediction for the longest straight; it is reported. Circuits with no long straight (Monaco,
Singapore) are kept: the rule applies there too.

### 2026-11-02: Calendar results: C1 held, C2 and C3 not held; the low-speed shift is not general

Run on the Kaggle T4 (results/fia_fix_calendar). Correction to the entry above: the run covers 18
circuits, not 17; Australia's track was already saved, so it is included here although its
OpenF1 race laps do not load. Check passed: the four original circuits reproduce results/fia_fix
exactly (Australia 75.156 / 75.015 s, China 89.260 / 89.244 s, Miami 85.871 / 85.834 s, Canada
70.408 / 70.348 s at 250 / 350 kW). 35 of 36 solves pass the convergence rule; the United States
at 350 kW fails and counts against every prediction. 14 circuits use the assumed 8.5 MJ limit.

- C1 (more super-clipping energy under 350 kW at 80% or more): HELD, 16 of 18. Monaco has no
  super-clipping under either cap (0.000 MJ both); the United States failed to converge, though
  it also shows more (2.72 -> 2.96 MJ).
- C2 (more super-clipping energy below 200 km/h at 80% or more): NOT HELD, 12 of 18. It falls at
  Hungary (0.70 -> 0.61 MJ), Spain (0.37 -> 0.33 MJ) and Bahrain (0.25 -> 0.24 MJ), is unchanged at
  Singapore (0.26 MJ) and Monaco (0), and the United States failed.
- C3 (no circuit slower by more than 0.02 s): NOT HELD, 17 of 18, only through the United States'
  failed solve; its lap is also faster (by 0.011 s). Every converged circuit is faster or equal
  under 350 kW, by 0.000 (Monaco) to 0.357 s (Italy).
- Exploratory: super-clipping energy on the longest straight falls at 15 of 18.

So across the calendar, in the model: the 350 kW cap raises super-clipping energy almost
everywhere and takes it off the end of the longest straight almost everywhere, but where the
extra energy is taken is not always below 200 km/h. The four-circuit statement "the extra
100 kW is used mainly at corner exits and lower speeds" does not generalise and is not used.

Refined re-runs of the two failed four-circuit solves (results/fia_fix/refined.csv): Australia
low car at 350 kW converges on the finer charge grid (641 levels): lap 77.612 s against the DP's
77.606 s; its gain over 250 kW becomes 0.278 s (from 0.385 s), still above F1's 0.20 s, with more
super-clipping energy (6.36 against 6.20 MJ) and a shorter longest stretch (3.68 against 4.38 s).
Australia high car at 350 kW fails on both finer grids (DP against replay 0.083 and 0.094 s). The
F1-F4 verdicts stay as written.

### 2026-11-02: Where the extra calendar super-clipping is taken (exploratory)

From results/fia_fix_calendar/location_split.csv (speed bands fixed on 2026-11-01, before this
run; combining the two lower bands was chosen after seeing it): under 350 kW, super-clipping
energy below 250 km/h rises at 17 of 18 circuits (all but Monaco, which has none), 16 of 18
counting only converged pairs as in C1-C3 (the United States' solve failed). Energy above
250 km/h falls at 10 of 18. Where C2 failed, the gain sits at 200-250 km/h instead: Hungary
+0.21 MJ, Spain +0.09 MJ, Bahrain +0.06 MJ. Consistent with the MGU-K taper in the model, which
allows more than 250 kW only below 310 km/h. Correction to 2026-11-01: 14 circuits, not 13, use
the assumed recharge limit (assumptions.csv lists 14). README finding 9 added.

## 2026-11-02: A hand-written CUDA kernel for the backward pass; predictions K1-K3

Why not Pallas, as planned: JAX's Pallas GPU kernels need compute capability 8.0 (Ampere) or
newer through the Triton backend, which JAX 0.11 also deprecates, or Hopper through Mosaic GPU.
The free Kaggle T4 is 7.5 (jax-ml/jax issue #26799; Pallas quickstart). A CUDA kernel compiled
at run time by CuPy (NVRTC) runs on the T4.

Design (src/erslens/cuda_dp.py): one thread per (speed, charge) state loops over the 19 power
commands, so the step's 4.7 million transitions stay in registers: the physics of jaxsim._step,
the bilinear lookup of the next point's value table (map_coordinates order 1, mode nearest), and
the minimum, in one kernel launch per track point. Divisions by values fixed per state are done
once as reciprocals, leaving one division and one square root per transition (the profiling
entries of 2026-10-31 show float64 arithmetic limits the transition on the T4). Selected with
ERSLENS_DP_BACKEND=cuda; the forward pass and replay stay in JAX, and the value tables pass
between CuPy and JAX through DLPack without copying.

Checked without a GPU: a NumPy twin of the kernel matches the XLA step to 1.4e-14 s on Canada's
fine grid for two cars at six track points, and the kernel's own source, compiled as C++ with
the thread indices stubbed, gives exactly the NumPy twin's values (tests/test_cuda_dp.py).

Predictions for the Kaggle T4, both backends in one session (scripts/cuda_benchmark.py; low car,
Australia, China, Miami and Canada):
K1. The two backends' value tables differ by at most 1e-9 s anywhere, at all four circuits.
K2. The CUDA backward pass is at least 2x faster than XLA's at all four circuits.
K3. A full solve with the CUDA backward pass gives the same lap time to 0.001 s and is at least
    1.5x faster, at all four circuits.

### 2026-11-02: CUDA kernel results: K1 and K3 held, K2 not held (1.86-1.96x)

Kaggle T4, both backends in one session (results/cuda_benchmark/t4.json, commit befaf5a):

| Circuit | Backward XLA / CUDA | Speed-up | Full solve XLA / CUDA | Speed-up | Largest value difference |
|---|---|---|---|---|---|
| Australia | 7.05 / 3.79 s | 1.86x | 58 / 31 s | 1.89x | 1.4e-12 s |
| China | 7.69 / 3.93 s | 1.96x | 60 / 32 s | 1.89x | 1.1e-12 s |
| Miami | 7.61 / 3.89 s | 1.96x | 59 / 31 s | 1.89x | 1.6e-12 s |
| Canada | 6.15 / 3.14 s | 1.96x | 49 / 26 s | 1.90x | 1.7e-12 s |

- K1 (value tables within 1e-9 s): HELD, 4 of 4; the largest difference anywhere is 1.7e-12 s, and
  the first-point checksums agree to the last digit at Australia, Miami and Canada (China differs
  in the 17th significant digit).
- K2 (backward pass at least 2x faster): NOT HELD, 0 of 4; 1.86-1.96x.
- K3 (same lap to 0.001 s and full solve at least 1.5x faster): HELD, 4 of 4. The lap times are
  bit-for-bit equal to XLA's at all four circuits (for example Australia 77.58125997731432 s).

Against the first T4 run (kaggle_gpu.json, command-last order, 2026-10-31), the solver is now
3.3-3.4x faster per backward pass (Australia 12.57 -> 3.79 s) and 3.2x per full solve (96.8 ->
30.6 s), with the same results. Compared with the M4 in the A/B runs (same order as XLA now,
2026-10-31), the CUDA pass is 7.4-7.9x faster at Australia and Canada; those runs were in
different sessions on different machines. One step now takes about 3.6 ms; why it is not faster
(float64 throughput, occupancy, or memory) has not been profiled, so no reason is claimed.

## 2026-11-02: Whole-race energy plans: which charge to carry from lap to lap; predictions W1-W3

Question: over a full race under the 2026 rules, where should the battery's charge be spent? The
Strategy Lab so far solves one lap that starts and ends at the same charge. A race can carry charge
between laps: bank energy early and spend it late, or the reverse.

Prior work: Duhr, Buccheri, Balerna, Cerofolini and Onder, "Minimum-Race-Time Energy Allocation
Strategies for the Hybrid-Electric Formula 1 Power Unit", IEEE Transactions on Vehicular
Technology 72(6), 2023, study race-level allocation for the 2014-2025 power unit with a team's
model. What is new here is the 2026 rules (350 kW MGU-K with its speed taper, the per-lap recharge
limit), the real 2026 circuits from public data, and open code on a free GPU.

Design (src/erslens/race.py, scripts/race_plan.py):
- Lap level. Nine charge levels, 0 to 4 MJ in 0.5 MJ steps. For every start level and end level,
  the fastest lap that starts at one, ends at or above the other (within 5 kJ), and harvests no
  more than the event's per-lap recharge limit. One backward pass of the DP aimed at an end level
  serves all nine start levels; a ladder of twelve harvest prices finds the fastest lap within the
  limit. Every lap kept is a simulator replay, so its time, harvest and end charge are measured.
  A candidate is dropped when the DP's predicted cost and its replay differ by more than 0.05 s,
  the Strategy Lab's convergence rule; the number dropped is saved.
- Race level. A DP over laps picks the level to carry from each lap to the next, starting at 2 MJ,
  with no rule on the finishing charge.
- Baselines. "Neutral": every lap starts and ends at 2 MJ. "Simple": neutral until the last lap,
  which spends down to whatever end level is fastest.

Assumptions: the low car; fuel and mass held at their mid-race values on every lap; no safety car,
traffic, pit-lap or Overtake mode; the race distance is the winner's laps from Jolpica. Circuits:
Australia, China, Miami, Canada (the four with recorded recharge limits and converged solves).

Seen before these predictions were written: a coarse trial on the demo circuit (0.25 km/h, 81
charge points, five levels, four prices). Its neutral lap was 74.399 s against the single-lap
solve's 74.361 s; the plan gained 0.63 s by spending 1 MJ early and the rest on the last lap; the
lap time depends on the charge carried by only about 0.005 s, so when to spend is close to a tie.
W2's range is informed by that trial.

Check first: the neutral lap must be within 0.05 s of the single-lap solve that starts at 2 MJ.
If it is not, the tables are not trusted and W1-W3 are not judged.

Predictions (Kaggle T4, ERSLENS_DP_BACKEND=cuda):
W1. At every circuit the best plan is within 0.1 s of the simple plan over the race.
W2. At every circuit the best plan is 0.1 to 1.0 s faster than the neutral plan over the race.
W3. At every circuit the best plan finishes the race at 0 MJ.

### 2026-11-02: Whole-race results: the check did not hold (3 of 4), so W1-W3 are not judged

Kaggle T4, CUDA backward pass, commit bc8ceef (results/race/). The tables were made twice in one
session by the same commit, and the four neutral laps agree to the printed digit.

| Circuit | Laps | Neutral lap / single-lap solve | Check (0.05 s) | Gain over neutral | Best minus simple |
|---|---|---|---|---|---|
| Australia | 58 | 77.890 / 77.890 s | ok | 0.425 s | 0.000 s |
| China | 56 | 91.999 / 91.997 s | ok | 0.695 s | 0.000 s |
| Miami | 57 | 88.321 / 88.244 s | FAILED (0.077 s) | 3.305 s | -2.742 s |
| Canada | 68 | 72.593 / 72.577 s | ok (0.016 s) | 3.059 s | -2.560 s |

By the rule written before the run, the tables are not trusted and W1-W3 are not judged.

Looked at after the run, not predicted. The lap that starts and ends at the same charge, by level
(s):

| Level (MJ) | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| Australia | 79.014 | 78.516 | 78.159 | 77.960 | 77.890 | 77.909 | 77.909 | 77.910 | 78.005 |
| China | 92.742 | 92.347 | 92.098 | 92.009 | 91.999 | 92.012 | 92.108 | 92.263 | 92.448 |
| Miami | 89.309 | 88.753 | 88.376 | 88.273 | 88.321 | 88.334 | 88.434 | 88.505 | 88.791 |
| Canada | 74.022 | 73.397 | 72.938 | 72.713 | 72.593 | 72.554 | 72.554 | 72.554 | 72.669 |

- Laps are slowest near an empty battery (about 1.0-1.1 s slower at 0 MJ than at 2 MJ) and slower
  again near a full one; probably because the battery's limits bind during the lap, not checked.
- At Australia and China the 2 MJ lap is the fastest, the plan holds 2 MJ and spends it on the
  last lap, and that last-lap spend is the whole gain (0.4-0.7 s).
- At Miami and Canada another level is faster than 2 MJ (Miami 1.5 MJ by 0.048 s; Canada 2.5-3.5
  MJ by 0.039 s), and the plan moves there on lap 1 and stays for every lap but the first and
  last: 0.048 s x 55 laps = 2.6 s and 0.039 s x 66 laps = 2.6 s, close to the "best minus simple"
  differences (2.74 and 2.56 s). The large gains are the
  choice of a steady level repeated every lap, not a way of spending energy.
- At Miami the single-lap solve on the refined grid starts at 2 MJ and runs 88.244 s, faster than
  every level in the table, so there the 1.5 MJ advantage is at least partly the base grid's
  error at 2 MJ. At Canada the refined 2 MJ lap (72.577 s) is still 0.023 s slower than the
  table's 2.5 MJ lap, so whether that advantage is real is not settled by these runs.
- Dropped candidates are counted per start level; China's are the most (8-42 per level).

What this changes: a whole-race plan built on a lap table magnifies per-lap errors by the number
of laps, so the table needs every level checked, not only 2 MJ. Not yet done: a lap table on the
refined grid, with the check applied at every level.

## 2026-11-03: A primary source for the per-race rules: the FIA's Power Unit Information documents

For every 2026 race the FIA Race Director issues a "Power Unit Information" document (fia.com,
decision documents). It gives the maximum recharge per lap for each session, a maximum PU power
reduction rate, the MGU-K DC power curves against car speed (standard, Overtake, an alternative
curve) and the lap-distance sectors where each applies (articles C5.2.8, C5.2.10, C5.12). The
project so far took the recharge limits from press reports and assumed 8.5 MJ at 14 circuits.

Read from the text of the documents (the PDFs themselves not yet read; layout partly lost):
- The first two recharge values are the race without and with Overtake, the third qualifying.
  This order matches the press-sourced values (RaceFans, Autosport, PlanetF1) at every event
  read that they cover: Australia 8.0/8.5/7.0, China 8.5/9.0/9.0, Japan 8.5/9.0/8.0 and Miami
  8.5/9.0/8.0 MJ. Canada's document is not yet read.
- Race limit without Overtake at the assumed circuits: Japan, Monaco, Barcelona, Hungary,
  Netherlands, Singapore and United States 8.5 MJ, as assumed; Italy (Monza) 7.0 MJ, not 8.5.
  Not yet read: Austria, Belgium, Britain, Spain (Madrid), Azerbaijan, Bahrain (at Sepang).
- The maximum PU power reduction rate is 50 kW/s at Australia and Monza and 100 kW/s at the
  other circuits read. Whether it is the same quantity as the 50 kW/s ramp in configs/car_2026.yaml
  (secondary source) is not checked.

Consequences: Italy's FIA-fix calendar result used the wrong recharge limit and is to be re-run
at 7.0 MJ. The config's statement that the 350 kW zones are not published was wrong and is
corrected. Planned: read all 18 documents as PDFs, take every recharge limit from them, and
then decide whether the sector power curves can be modelled.

### 2026-11-03: The FIA documents as PDFs, and the rulebook: three assumed limits were wrong

Read as PDFs (pdftotext -layout): Section C, Issue 17 (28 April 2026), and the Power Unit
Information documents for Canada, Austria, Britain, Belgium, Italy, Spain (V2), Azerbaijan,
Bahrain at Sepang and Mexico City. The table's column order is printed in the PDFs: Race with
Overtake not active, Race with Overtake active, Qualifying, Free Practice, Out laps.

| Circuit | Race limit (MJ) | Qualifying (MJ) | Power-limited distance | Reduction rate |
|---|---|---|---|---|
| Canada | 8.0 | 6.0 | 2682 m | 100 kW/s |
| Austria | 8.0 | 6.0 | 2923 m | 100 kW/s |
| Britain | 8.0 | 6.5 | 3833 m | 50 kW/s |
| Belgium | 8.5 | 7.0 | 4594 m | 50 kW/s |
| Italy | 7.0 | 5.0 | 4218 m | 50 kW/s |
| Spain (Madrid) | 8.5 | 7.5 | 3206 m | 100 kW/s |
| Azerbaijan | 8.5 | 8.5 | 3796 m | 50 kW/s |
| Bahrain (Sepang) | 8.5 | 7.5 | 3365 m | 100 kW/s |
| Mexico City | 8.5 | 8.5 | 2101 m | 100 kW/s |

- Against the 8.5 MJ assumed in the calendar run: right at 11 of 14 circuits, wrong at Austria
  (8.0), Britain (8.0) and Italy (7.0). The earlier entry's "7 of 8 checked" is superseded.
  Canada agrees with the press-sourced 8.0/6.0 MJ already in the config.
- Section C confirms the model's taper (C5.2.8 i: 1800 - 5v kW below 340 km/h, 6900 - 20v kW
  from 340 to 345 km/h, 0 above) and the 4 MJ window (C5.2.9). C5.2.8 iii, in named race
  sectors: 250 kW below 310 km/h, then the same taper. Which document column lists those
  sectors needs care: the PDFs have a column "sectors where the alternative power curve
  applies in Sprint & Race" and, in the curve legend, "Main overtaking zones" against "Other
  parts of the lap"; not resolved, so the config keeps 250 kW everywhere as the extreme bound.
- C5.12.6 limits the reduction of the driver's maximum power demand, while the MGU-K gives more
  than 100 kW, to 50 kW in any 1 s where the power-limited distance exceeds 3500 m, else 100 kW.
  All 13 documents read state the rate that this rule gives for their distance. The model's
  single 50 kW/s ramp (secondary source) is therefore right only at the 50 kW/s races; the
  ramp test of 2026-10 (1 of 7 circuits) mixed both kinds and is not re-judged here.

Changes: configs/rules_2026_races.yaml now holds race and qualifying limits for all 18 circuits
from the FIA documents, so no run needs --assume-recharge-mj. Re-run planned for the three
corrected circuits, original car, both caps (scripts/kaggle_fia_fix_corrected.md). What will be
reported: C1-C3 re-counted with the corrected rows replacing the assumed ones; the verdicts
recorded on 2026-11-01 stay as recorded, and any change is reported as a correction.

### 2026-11-03: Re-run with the FIA limits: no verdict changes

Kaggle T4, commit 2551d47, XLA backend, original car, both caps (results/fia_fix_corrected). The
six rows replace the assumed-limit rows in results/fia_fix_calendar_fia; the first run stays
unchanged in results/fia_fix_calendar.

| Circuit (FIA limit) | Lap gain under 350 kW, assumed / FIA | Super-clip energy 250 -> 350 kW, FIA (MJ) | Converged |
|---|---|---|---|
| Austria (8.0 MJ) | 0.145 / 0.146 s | 4.19 -> 5.10 | both |
| Britain (8.0 MJ) | 0.126 / 0.079 s | 3.82 -> 4.24 | both |
| Italy (7.0 MJ) | 0.357 / 0.201 s | 4.79 -> 4.91 | both |

- Austria barely changes: its optimal laps harvest 7.6-8.0 MJ, so the limit hardly binds.
- C1 held 16 of 18, C2 not held 12 of 18, C3 not held 17 of 18, less energy on the longest
  straight 15 of 18, more below 250 km/h 16 of 18: all as recorded on 2026-11-01.
- The FIA-fix page now shows results/fia_fix_calendar_fia, with no circuit marked as assumed.

### 2026-11-03: The current rulebooks: Section C Issue 21 and Section B Issue 09

Issue 17 of Section C, read earlier today, is not the current one: Issue 21 (19 October 2026) and
Section B Issue 09 (1 October 2026) are. Read as PDFs:

- C5.2.7-C5.2.9 as in Issue 17: 350 kW absolute, the taper 1800 - 5v kW below 340 km/h and
  6900 - 20v kW from 340 to 345 km/h, the 4 MJ window. The README now cites Issue 21.
- C5.2.10: 8.5 MJ per lap, reducible to 7 MJ where the FIA finds braking and partial-load
  harvesting cannot exceed 7 MJ (Monza's 7.0 MJ is this case); +0.5 MJ with Overtake.
- C5.12.6 in Issue 17 ended "the resulting electrical DC power of the ERS-K must remain above
  -250 kW", which reads as a 250 kW super-clip limit, against the FIA's statement of 20 April
  2026 that peak super-clip power rose to 350 kW from Miami. In Issue 21 that sentence is gone
  and the total power reduction is limited to 700 kW. So the current rule no longer sets a
  250 kW floor, consistent with the FIA statement that finding 9 is built on. (Issue 17's text
  came out as "6700kW" and "-250kW"; tracked deletions do not survive pdftotext, so what Issue
  17 itself intended is not settled here.)
- C5.2.8 iii now applies "during any power limited period": 250 kW below 310 km/h, then the
  taper, on specified race sectors. B7.2.1 b xii makes the FIA list, per circuit, "the sectors
  where this limit curve applies", which settles this morning's open question: the 250 kW
  sectors are the documents' column "sectors where the alternative power curve applies in
  Sprint & Race" (for example Monza T4-T7, 2100-2800 m).
- B7.2.1 b vi: the maximum reduction rate (50 or 100 kW/s, C5.12.6) is set per race, as found.

Nothing in the results changes. Planned: model the 250 kW curve on each race's named sectors
(lap distance mapped from the FIA centreline to the track files) in place of the 250 kW-everywhere
bound, as a new experiment with its predictions written first.

## 2026-11-03: The FIA's real 250 kW sectors in the Strategy Lab; predictions P1-P3

Question: from Miami the MGU-K is limited to 250 kW below 310 km/h in race sectors that the FIA
names for each circuit (Section C Iss 21, C5.2.8 iii; Section B Iss 09, B7.2.1 b xii). So far
the model bounded this only by 250 kW on the whole lap. What does the real rule cost, and where
does the optimal car put its energy instead?

Design:
- A per-point deployment cap (Track.deploy_cap_w) passes through jaxsim._step, the DP (XLA and
  the CUDA kernel) and the replay. With no sectors the results are unchanged bit for bit, and a
  sector covering the whole lap equals the old 250 kW-everywhere bound bit for bit
  (tests/test_sectors.py); the kernel's source compiled as C++ matches its NumPy twin with the
  cap on (tests/test_cuda_dp.py).
- Sectors (configs/deploy_sectors_2026.yaml) are the documents' column "sectors where the
  alternative power curve defined above applies in Sprint & Race", bracketed (qualifying-only)
  windows excluded. FIA lap distance is scaled to each track file's length (they differ from
  the FIA centreline by 0.6-2.0%); both are assumed to start at the control line.
- Each circuit is solved three ways, original car, the event's FIA race limits, 350 kW
  super-clip: "none", "fia", "everywhere" (scripts/sectors_run.py). Circuits: every post-Miami
  circuit whose sectors are recorded before the run.

Assumptions and limits: Issue 21 applies the curve "during any power limited period"; what the
ECU counts as one is in FIA-F1-DOC-058, which is not public, so the model applies the limit
whenever the car is in a sector, an upper bound on its effect; "none" is the lower bound, so the
real rule's effect lies between the two. Public descriptions agree only in outline: the ECU
enters "power limited pending" then "power limited", during which the driver's maximum power
demand is reduced and cannot rise again except with Boost (C5.12.4-C5.12.5); what starts a
period is in DOC-058 (searched 2026-11-03: not public). Overtake mode is not modelled.
Alignment error of the windows is probably tens of metres; not measured.

Circuits (all sectors read from the PDFs): Miami, Canada, Barcelona, Austria, Britain, Belgium,
Hungary, Netherlands, Italy, Spain, Azerbaijan, Bahrain (Sepang), Singapore, United States: 14.
Monaco is left out: its document lists no such sectors. Australia, China and Japan raced before
the rule. A check of the alignment, made before any solve: inside the sectors a larger share of
points is corner-limited than over the whole lap at all 14 (for example Hungary 0.72 against
0.48, Miami 0.66 against 0.33; weakest Bahrain 0.37 against 0.34), as expected of the FIA's
"twisty" parts of the lap. Sector share of the lap: 0.12 (Italy) to 0.66 (Spain).

Nothing has been seen: the code was smoke-tested on one circuit with its output discarded.

Predictions (Kaggle T4, ERSLENS_DP_BACKEND=cuda; a circuit counts only if all three solves pass
the 0.05 s convergence rule):
P1. At every circuit, lap time none <= fia <= everywhere, each within 0.02 s.
P2. At 80% or more of circuits the FIA sectors cost at most half of what 250 kW everywhere
    costs, relative to no sector limit.
P3. At 80% or more of circuits the optimal lap deploys less energy inside the sectors and more
    outside them than with no sector limit.

### 2026-11-03: 250 kW sectors: P1-P3 not held, and a solver bug found through them

Kaggle T4, CUDA backward pass, commit e9fcf5e (results/sectors, kept as run).

- P1 (none <= fia <= everywhere): NOT HELD, 10 of 14. P2 (sectors cost at most half of
  everywhere, 80%): NOT HELD, 11 of 14 (Spain 0.242 against 0.476 s; Azerbaijan and United States
  unconverged). P3 (energy moves out of the sectors, 80%): NOT HELD, 9 of 14.
- At the 10 circuits with three converged solves and no anomaly, the FIA sectors cost 0.032-0.242
  s per lap (median about 0.08 s) against 0.27-0.56 s for 250 kW everywhere (median about 0.49 s).

Looked at after the run. At Britain and Singapore the "fia" lap was faster than "none" (by 0.087
and 0.207 s), which an extra limit cannot do. Both laps harvest exactly the recharge limit and
end the lap 0.57 and 1.89 MJ below their starting charge, so they are not charge-neutral laps.

Cause. Braking harvest in jaxsim._step happens whatever the command, and the replay (correctly)
stops harvesting once the lap's recharge limit is reached. The DP prices harvest to respect the
limit, but no price can reduce braking harvest, so where braking alone could recover more than
the limit the DP plans with energy the replay will not get, and the lap ends short. The price
search could not see it, because it read harvest from the replay, which never exceeds the limit.
The 0.05 s rule did not catch every case, because the lost harvest at the end of the lap changes
the charge more than the lap time.

How far it reaches (laps ending more than 10 kJ below their start, from the saved results):
results/sectors 6 of 42 (2 of them passed the 0.05 s rule: Britain fia, Singapore fia);
results/fia_fix 2 of 40 (Australia, low and high car, 350 kW; both already unconverged);
results/fia_fix_calendar and _fia 2 of 36 (United States, both caps; already unconverged);
Strategy Lab runs 54 of 945 rows across seven result sets, 47 already excluded by the 0.05 s
rule and 7 not (legal-car sweep, no-taper and 8 MJ variants at Australia, China and Miami).
The whole-race lap tables of 2026-11-02 already dropped any lap ending below its target.

Fix (tests/test_optimal.py, tests/test_cuda_dp.py):
- For the DP only (optimal.dp_car), braking harvest is at most what the command asks
  (CarParams.regen_by_command), as brake-by-wire allows; the most negative command gives the
  old full harvest, so every old choice is still available. The simulator's other users (M2,
  simple rules) are unchanged.
- The price search tests the harvest the plan would take with the limit lifted.
- The convergence rule now also requires the lap to end no more than 5 kJ below its start
  (strategy.solution_ok, and in strategy.resolve_runs for saved rows).
- On the demo circuit with limits of 1.0, 3.0 and 8.5 MJ every lap now keeps its charge; on a
  short test track the non-binding case is unchanged to the microsecond, and a binding case the
  old solver solved validly is unchanged (3.0 MJ) or 0.13 s faster (2.0 MJ, where the old lap
  ended 324 kJ above its start).

Consequence: every DP result was computed with the old solver. They are re-run with the fixed
one, starting with the sectors and FIA-fix experiments, then the Strategy Lab. No new
predictions: P1-P3, C1-C3, F1-F4 and S1-S7 are re-judged on the re-runs, the verdicts recorded
before stay as recorded, and any change is reported as a correction.

Re-check of the saved Strategy Lab rows under the new rule (no re-run yet; strategy_evaluate.py on
results/strategy, strategy_q_low, strategy_q_high): no verdict changes. Counts that moved:
original car S2 China 27 -> 26 of 27; high car S2 Australia 18 -> 17 of 27; high car, Miami,
8 MJ limit now excluded (it had been 0.383 s faster than with 8.5 MJ, which a lower limit cannot
give: the lap ended 2.0 MJ short). The Strategy Lab page drops the same two sweep cars.

### 2026-11-03: Re-run with the fixed solver, part 1: sectors and FIA-fix

Kaggle T4, CUDA backward pass, commit 0ca0e75 (results/sectors_fixed, fia_fix_calendar_fixed,
fia_fix_fixed). Every one of the 118 solves passes the convergence rule, now including the end
charge; every lap ends 0.1-258 kJ above its start. The six laps that had ended short are 0.09-0.31
s slower than before; every other lap moved by at most 0.03 s, in either direction.

sectors_fixed/runs.csv came back without its header row: the script wrote the header only when
the file did not exist, so an empty file left by an interrupted first attempt skipped it. The
rows are complete (42) and were read with the script's column list; the script now also writes
the header into an empty file.

Sectors (predictions of 2026-11-03), corrected solver:
- P1 HELD, 14 of 14. P2 HELD, 14 of 14. P3 HELD, 13 of 14 (Singapore: 0.005 MJ less outside).
- The FIA sectors cost 0.007-0.216 s per lap (Britain 0.007, Italy 0.008, Spain 0.216), against
  0.261-0.564 s for 250 kW everywhere. Recorded on the first run: P1-P3 not held.

FIA-fix calendar (C1-C3 of 2026-11-01), corrected solver, FIA recharge limits:
- C1 HELD, 17 of 18 (Monaco: no super-clipping either way). C2 NOT HELD, 14 of 18 (Hungary,
  Monaco, Spain, United States). C3 HELD, 18 of 18. Exploratory: less on the longest straight 16
  of 18, more below 250 km/h 17 of 18. Recorded on 2026-11-01: C1 held 16, C2 not held 12, C3
  not held 17; the United States solves that failed then fail no longer.
FIA-fix, four circuits, three cars (F1-F4 of 2026-11-01), corrected solver:
- F1 NOT HELD, 10 of 12 (Australia low and high cars gain 0.274 and 0.256 s, above the predicted
  0.20 s). F2 HELD, 12 of 12. F3 HELD, 12 of 12. F4 HELD, 4 of 4. Super-clipping time falls at
  all 12 pairs, its energy rises 3-20%. Recorded on 2026-11-01: F1 not held 10, F2 not held 8,
  F3 held 10, F4 held.

Changed verdicts: C3 and F2, not held to held; both of their failures had come from solves the bug
broke. The README, the FIA-fix page and docs/fia_fix_dose.png now use these runs; the first runs
stay in results/ unchanged. Next: the Strategy Lab re-run (finding 8).

### 2026-11-03: Strategy Lab re-run with the fixed solver: plan

All three cars of finding 8 (original, both ends of the calibration ridge) are re-run in full with
the fixed solver, every stage then --rules then --refine, into results/strategy_rules_q_fixed,
strategy_q_low_fixed and strategy_q_high_fixed (scripts/kaggle_rerun_strategy.md; the tracks
are the saved results/tracks files, which scripts/export_tracks.py wrote from the tracks every
Strategy Lab result used). Of the 420 saved DP rows, 290 harvest within 0.05 MJ of their limit,
where the fix can change the result. Check before anything is reported: rows whose limit did not
bind must reproduce the saved rows to 0.001 s; any larger difference is a code or track error,
and nothing is reported until it is found. Then S1-S7 are re-judged; verdicts recorded before
stay as recorded.

## 2026-11-04: Strategy Lab re-run with the fixed solver: results

Kaggle T4 x2, CUDA backward pass, commit a15e09f (results/strategy_rules_q_fixed,
strategy_q_low_fixed, strategy_q_high_fixed). 138 of 138 DP results per car pass the convergence
rule, now with the end charge (original 0 refined, low-drag end 4, high-drag end 0); no lap ends
below its start charge.

The check written before the run did not pass as written. Rows whose harvest had been more than
0.05 MJ under the limit were to reproduce the saved rows to 0.001 s; 17, 28 and 39 of them
differ, by up to 0.097 s. Found before anything else was looked at:
- The tracks and the rest of the code are the same: every simple-rule row (no DP) reproduces to
  the printed digit at all 12 (car, circuit) pairs.
- One differing row (high-drag end, China, sweep car i2d2m2) re-solved here on the CPU: the code
  before the fix (e9fcf5e) gives 92.2641 s, the saved row exactly, and the fixed code gives
  92.1693 s, the new row exactly. The old solve had a harvest price of 4.1e-7 s/J although it
  harvested only 8.30 of 8.5 MJ and ended 79 kJ above its start: with braking harvest beyond the
  price's reach, the price could only hold back super-clipping. So "harvest under the limit"
  was the wrong test for "the fix cannot change this row"; the right one is a zero price, which
  runs.csv does not record.
- Of all DP rows, 74, 89 and 105 per car are faster now, 56, 39 and 19 within 0.005 s; 20 are
  slower, 14 of them laps that had ended short, the other 6 by 0.007-0.034 s, inside the 0.05 s
  rule. The M2 (gradient) rows differ by up to 1.9 s: M2 is not touched by the fix, and as found
  in S6 it stalls in local optima, so different floating-point hardware lands it elsewhere.

Re-judged on these runs (verdicts recorded 2026-10-22 and 2026-10-28 stay as recorded):
- Changed, held to not held: S3 for the original car with the car-file limit (2 of 4: Miami's
  clip ratio without the taper is 0.51 against the 0.50 threshold, 0.00 before) and with the
  per-race limits (2 of 4, the same Miami case); S1 with the per-race limits for the high-drag end
  (Australia 0.70); S2 for the low-drag end (China 21 of 27, 78%).
- Unchanged: S1 with the car-file limit held on all three cars; S2 held for the original car and
  not held at the high-drag end; S4 held for the original and low-drag cars, not at the high-drag
  end; S5, S6, S7 not held on every car. S3 still holds for both ridge ends with the car-file
  limit and for the low-drag end with the per-race limits.
- Several clip ratios lie within 0.01-0.2 of the 0.50 threshold, so S1 and S3 are fragile:
  "clipping is chosen, not only forced by the taper" now holds for two of the three cars with the
  car-file limit and one of three with the per-race limits.
- Recomputed with scripts/strategy_diagnose.py (diagnostics.md in each _fixed folder): the
  optimum is bang-bang on every car (95-100% of full-throttle points at the cap or at zero; first
  runs 95-99%). Peak to braking point against the middle half of real laps: the original car's
  optimum peaks too late at all four circuits (as before); the low-drag end is inside at
  Australia and China, the high-drag end at China and Canada, two of four each (first runs: one
  to three). Not recomputed: plausibility and correlation (results/strategy).

The Strategy Lab page and the README now use these runs; the first runs stay in results/.

## 2026-11-04: Whole-race plans re-run with the fixed solver; the check now covers every level

The lap tables of 2026-11-02 were built with the old solver (their own filter already dropped laps
ending below their target, but the price search could still be pushed by braking harvest it could
not control). They are rebuilt for the same four circuits, same car, levels, price ladder and grid
(0.125 km/h, 321 charge points), into results/race_fixed.

The check is made stricter before the run, because of what the first run showed (a whole-race
plan repeats a per-lap error at every lap): the same-charge lap at every one of the nine levels,
not only at 2 MJ, must be within 0.05 s of a single-lap solve that starts and ends at that level,
and all nine single-lap solves must pass the convergence rule. If it fails, W1-W3 are not judged.
W1-W3 are unchanged from 2026-11-02. This run is not blind: the first run's tables and plans have
been seen (2026-11-02 entries).

## 2026-11-04: A modelling error: the speed taper was applied to harvesting too

Found while reading the 2027 Technical Regulations (Section C Iss 04), and checked in the current
2026 text (Section C Iss 21): article C5.2.8's speed formula limits "the electrical DC power of the
ERS-K used to propel the car". Harvesting is limited by the absolute ERS-K power, C5.2.7 (350 kW),
by the super-clip limit, and by the per-lap recharge (C5.2.10); no article limits harvesting by
car speed (searched for harvest, recharge, recover, regenerate, negative). The model has applied
the propulsion taper to super-clipping and braking harvest as well (simulate.py, jaxsim._step,
the CUDA kernel), so above 290 km/h it let the car harvest less than the rules allow. The
explanation of finding 9 relied on this explicitly (2026-11-01: "the MGU-K may harvest 350 kW
only up to 290 km/h").

Fix: harvesting is limited by CarParams.mguk_power_w (C5.2.7); CarParams.harvest_taper=True
restores the old behaviour, so earlier results stay reproducible (tests/test_harvest_limit.py; the
CUDA kernel's source still matches its NumPy twin, now also at a high-speed point). The
estimator studies (findings 1, 2, 5, 6) do not need this to be judged: their ground truth comes
from the same simulator they are tested in, and the straight-fit and synthetic-straight models
already left harvesting untapered; their re-check is listed as pending, not done.

Re-run of every DP experiment with the corrected limit, into *_h folders
(scripts/kaggle_rerun_harvest.md): FIA-fix calendar and four circuits, the 250 kW sectors, the
Strategy Lab (three cars) and the whole-race lap tables (with the every-level check of earlier
today). All earlier predictions (S1-S7, F1-F4, C1-C3, P1-P3, W1-W3) are re-judged on it as a
correction. Predictions written before the run, about the correction itself (original car unless
said; a solve counts only if it passes the convergence rule):
H1. No solve in the FIA-fix calendar, four-circuit and sectors re-runs is slower than the same
    solve with the tapered harvest (the _fixed runs) by more than 0.02 s: the car gains freedom.
H2. Under the 350 kW cap, super-clipping energy on the longest straight is higher than with the
    tapered harvest at 80% or more of the circuits that super-clip there in either run.
H3. The exploratory count "less super-clipping energy on the longest straight under 350 kW than
    under 250 kW" (16 of 18 with the tapered harvest) falls below 15 of 18.

## 2026-11-13: Harvest-limit correction: results, and a price-resolution limit found

The combined re-run of 2026-11-04 (scripts/kaggle_rerun_harvest.md, commit add46ee, two T4s) is in
the *_h folders; its two logs are in results/rerun_h_logs. No run failed. Two earlier attempts were
lost when the Kaggle session ended before the zip was downloaded; this run's printed summary lines
match the first of them to the last digit.

Verdicts on the predictions written before the run (scripts/harvest_verdicts.py):
- H1 not held. 118 converged pairs (36 calendar, 40 four-circuit, 42 sectors); two are slower than
  with the tapered harvest by more than 0.02 s, and they are one solve run twice: Bahrain, 350 kW,
  no sector limit, 92.556 to 92.583 s (+0.026 s). Mean change -0.016, -0.011 and -0.025 s. A
  freer car cannot be slower at the true optimum, so this is the solver: the new solve harvests
  8.34 of the 8.5 MJ limit (the old one 8.42), and its own prediction is also 0.025 s slower, so
  the harvest price was left above the one at which the limit just binds. solve_refined bisects
  that price only four times on the fine grid. Bahrain's 250 kW solve lost 0.012 s the same way,
  which is also why Bahrain is the one circuit where 350 kW is slower than 250 kW (by 0.020 s,
  exactly at C3's limit).
- H2 held: under 350 kW, super-clipping energy on the longest straight is higher at 16 of 16
  circuits that super-clip there (Monaco and Singapore none), by 0.01-0.18 MJ.
- H3 held: "less on the longest straight under 350 than under 250 kW" falls from 16 to 13 of 18
  (not China, 0.06 kJ higher; Netherlands; Spain; Monaco and Singapore, none).

Earlier predictions re-judged on these runs (as a correction; earlier verdicts stay as recorded):
- C1 held 15 of 18 (17 before; not Bahrain, Spain, Monaco). C2 not held 13 of 18 (14). C3 held
  18 of 18 (Bahrain -0.020 s). Super-clip energy below 250 km/h is higher at 14 of 18 (17 before).
- F1 not held 10 of 12 (Australia, low and high-drag cars, 0.278 and 0.270 s against 0.20); F2, F3,
  F4 held as before. Super-clip energy rises 3.5-21.9% with the cap (3-20% before).
- P1 and P2 held 14 of 14; P3 now 14 of 14 (13 before; Singapore now moves energy out of its
  sectors). The sectors cost 0.028-0.226 s per lap (Britain and Italy least, Spain most) against
  0.267-0.568 s for 250 kW everywhere; summed over the 14 circuits, the old bound is 5.5 times the
  sectors' cost.
- Strategy Lab, all three cars: every verdict is the same as on the _fixed runs (S1-S7, and S1, S3,
  S4 with the per-race limits); 138 of 138 DP results per car pass the convergence rule. Values that
  moved: the original car's S3 ratios are Australia 0.51 and Miami 0.51 (threshold 0.50); the
  high-drag end's S2 at Australia is 70% (59%); S5's gap is 1.77-3.66 s. The optimum is bang-bang
  on every car (95-99% of full-throttle points at the cap or zero); peak to braking point inside the
  middle half of real laps: original car 0 of 4, low-drag end Australia and China, high-drag end
  China and Canada (unchanged).
- Whole-race plans: the check written before the run failed (same-charge laps against single-lap
  solves: Australia 0.003 s, China 0.074 s at 3.5 MJ, Miami 0.107 s at 2.5 MJ, Canada 0.034 s;
  limit 0.05 s), so W1-W3 are again not judged.

Looking at the failed check before anything else: every table lap that misses is slower than the
single solve, never faster, and it is a lap whose harvest limit binds: at Miami 2.5 MJ the table lap
harvests 8.06 of 8.5 MJ at the ladder price 3e-7 s/J. The table takes the best of a fixed price
ladder (... 2e-7, 3e-7, 4e-7 ...); where the binding price falls between two steps, the next step up
leaves energy unused. The single-lap solve bisects the price. The same cause, at a smaller scale
(four bisection steps), explains H1's Bahrain case.

Fix to the lap table (src/erslens/race.py): after the ladder, every lap with a non-zero price is
re-solved by four bisection steps between its ladder price and the step below, keeping a lap only
if it is faster, within the recharge limit and ends at its target; the same rule as solve_refined.
Test: tests/test_race.py (refinement never slows a feasible lap or breaks the limit).

Predictions for the next run, written before it (scripts/kaggle_race_refined.md; tables into
results/race_h2, the price check into results/price_resolution):
R1. With the refined table, the every-level check passes at all four circuits (every same-charge lap
    within 0.05 s of its single-lap solve). Only then are W1-W3 judged, unchanged from 2026-11-02.
R2. Bahrain with ten fine bisection steps instead of four: the 350 kW lap is no slower than the
    tapered-harvest solve (92.556 s), and it harvests at least 8.45 MJ.
R3. With ten steps, Bahrain's 350 kW lap is no slower than its 250 kW lap.
If R2 holds, solve_refined's default becomes the larger number of steps and H1's failure is
recorded as a solver-resolution limit; findings 8, 9 and 11 are not re-run for it, because every
other pair got slower by more than 0.02 s.

## 2026-11-13: An optimality certificate for every solve; prediction R4

Before running R1-R3, a better question than "is the price search fine enough?": how far can any
solve be from the best lap the recharge limit allows? Weak duality answers it at no extra cost.
For a harvest price p the DP returns J(p) = min (T + p H) over the laps it can represent; any lap
with H <= B therefore has T >= J(p) - p B. The best of these values over every price a solve tries
is a lower bound, and the solve's DP lap time minus it is a proven optimality gap on the DP's own
model and grid (src/erslens/optimal.py: Solution.dual_bound_s, optimality_gap_s; the lap table
keeps one bound per start and end charge). It says nothing about grid or model error, which the
convergence rule and the calibration cover, and a non-convex problem can keep a gap that no price
closes, which is why it is reported and not assumed. Tests: tests/test_optimal.py (no lap within
the limit at any price beats the bound; no gap without a binding limit).

Alternatives considered: the harvest used so far as a third DP state makes the limit exact but
multiplies the work by the number of harvest levels (about 40 for 0.2 MJ steps); a denser price
ladder is cheaper but proves nothing.

R4, written before the run: with ten bisection steps, Bahrain's 350 kW solve has an optimality gap
of at most 0.01 s; with four, its gap is larger than with ten. Exploratory, not a prediction:
the gaps of every table lap and single-lap solve, printed by race_plan.py tables.

## 2026-11-13: Results of R1-R4, and W1-W3 judged at last

Run: scripts/kaggle_race_refined.md, commit 9922ba4 (the certificate patch), two T4s. Tables in
results/race_h2 (logs in results/race_h2/logs), the price check in results/price_resolution.

- R1 held: same-charge table laps against single-lap solves, largest gap per circuit Australia
  0.002 s, China 0.006 s, Miami 0.005 s, Canada 0.002 s (was 0.003, 0.074, 0.107, 0.034); every
  single solve passes the convergence rule.
- R2 held: Bahrain, 350 kW, ten steps: 92.528 s (tapered-harvest solve 92.556 s), 8.49 of 8.5 MJ.
- R3 held: with ten steps, 350 kW (92.528 s) is faster than 250 kW (92.531 s); with four it was
  slower by 0.020 s.
- R4 held: optimality gap at 350 kW 0.056 s with four steps, 0.003 s with ten (250 kW: 0.034 and
  0.002 s).

W1-W3 (2026-11-02), judged because R1 held (scripts/race_plan.py plans; the race lengths, which
the script reads from the Jolpica API, were taken from results/race/plans.csv because this
session cannot reach the API: 58, 56, 57, 68 laps):
- W1 not held, 2 of 4: the best plan beats the simple plan by 0.45 s at Australia and 1.42 s at
  Canada (China 0.015 s, Miami 0.009 s).
- W2 not held, 3 of 4: gain over the neutral plan 0.87, 0.73, 0.49 s, and 1.88 s at Canada.
- W3 not held, 3 of 4: Miami finishes at 0.5 MJ.
Looking afterwards: at Australia and Canada the plan raises the charge from 2 to 2.5 MJ on lap 1,
holds it, and spends it on the last lap. The single-lap solves, whose optimality gaps are at most
0.003 s there, confirm that a charge-neutral lap at 2.5-3.5 MJ is faster than at 2 MJ by 0.008 s
(Australia) and 0.023 s (Canada), so the 2 MJ neutral plan was not the best neutral plan; the
lap-time curve over charge is flat from 2.5 to 3.5 MJ and rises at both ends (low charge runs the
battery short within the lap, 4 MJ leaves no room to harvest). At China and Miami 2 MJ is already
on the flat part and the plan only spends at the end. Table laps' own optimality gaps are up to
0.052 s (China), larger than these per-lap differences, which is why the single-lap solves are
the evidence here; a table lap can also sit up to 0.011 s below its bound because the bound is on
the DP's model and the lap is a replay.

The decision written before the run, "findings 8, 9 and 11 are not re-run", assumed every other
solve was as close to optimal as H1's 0.02 s; R4 shows a four-step solve can be 0.056 s off, more
than the 0.02 s tolerances in C3 and P1. So that decision is reversed, before any new result: the
default becomes ten steps (solve_refined), every experiment records its optimality gap (runs.csv
column optimality_gap_s), and findings 8, 9 and 11 are re-run into *_c folders
(scripts/kaggle_rerun_certified.md). The *_h results stay in results/.

Predictions for that re-run, written before it:
K1. At least 95% of DP solves in the FIA-fix (calendar and four circuits), sectors and Strategy
    Lab runs have an optimality gap of at most 0.01 s.
K2. No verdict among C1-C3, F1-F4, P1-P3 and S1-S7 (with the per-race variants) differs from the
    *_h runs.
K3. Under 350 kW no circuit's lap is slower than under 250 kW (C3 with a zero tolerance).

## 2026-11-13: Re-checking the estimator findings; finding 2's numbers were stale

The harvest correction left findings 1, 2, 5 and 6 to be re-checked (2026-11-04). Each was re-run
here where a laptop can, at the current commit and at older ones (git worktree), to see what moved
and why.
- Finding 1 (identifiability): reproduces exactly (2.53, 1.65 and 0.76 MJ). It involves only
  deployment.
- Finding 2 (matched-speed power drop): does not reproduce. scripts/energy_validate.py gives
  correlation 0.98, mean absolute error 19.6 kW on a 265 kW mean, bias -14.2 kW, 62% of clipping
  laps measurable, no false positives; the README said 0.992, 19.5 kW, 328 kW. Running the script
  at each commit that touched its code: 8f62b40 (2026-10-01) gives the README's numbers; 7c232b2
  (2026-10-02, the regulation taper) gives 0.976, 21.4 kW on 296 kW; it stays there until the
  harvest correction (add46ee) gives today's. So the README's numbers were stale from 2026-10-02,
  a day after they were measured, and nobody noticed because nothing re-ran them. Why each change
  lowers the mean true drop was not investigated. The conclusion (the estimator
  tracks the true power drop within about 20 kW without knowing drag or engine power) stands. A 5%
  mass error still shifts estimates by about 5% (238 and 263 kW against 250 kW).
- Finding 6 (lap time lost): the stress test reproduces the logged numbers exactly with 20 laps
  per scenario (0.028, 0.051, 0.028, 0.030 and 0.062 s median error); its fitted model never
  tapered harvesting. The script's default is now 30 laps per scenario, which gives 0.026-0.051 s.
- Finding 5 (neural networks): not re-run (five seeds of training). Its data generator
  (src/erslens/synthstraight.py) and the physics it calls are unchanged since the results, and the
  fields added to CarParams since then all default to no effect, so the same code path produces it.

Fix: README finding 2 corrected. New tests/test_readme_claims.py recomputes the README's finding 1
table and finding 2 numbers and fails if the text differs, so these cannot go stale again
silently. Real-data findings (3, 4, 6 on real laps) need the FastF1 cache on the Mac and are still
listed as pending.

## 2026-11-13: Before a 2027 forecast, a 2026 hindcast; predictions Y1-Y2

A forecast for 2027 (rules ratified: Section C Issue 04, Section B Issue 01) is only worth making if
the same model reproduces what 2026 cars did. The Strategy Lab has the lap-time optimum at 18
circuits (results/fia_fix_calendar_h); the clipping detector has what real cars did on 17 of them
(results/multi_rebased/R/race_summary.csv). They have never been compared circuit by circuit.

Model quantity: on the lap's longest full-throttle run (longest_free_run of v_limit, as in
fia_fix_figures.location_split), the speed lost between the run's peak speed and its end, in km/h,
for the original car under the super-clip cap in force at that race (250 kW before Miami, 350 kW
from Miami). Observed quantity: the race's median flat-out speed drop (drop_kmh_median), races with
used = True. Written before computing either side; not blind, because both tables' clipping
summaries have been seen separately (findings 3 and 9), never paired.

Y1. Spearman correlation between the two over the races they share is at least 0.6.
Y2. The model loses at least 3 km/h exactly where at least half the real laps clip
    (clip_share >= 0.5), at 80% or more of the shared races.
If Y1 fails, the model does not rank circuits as real cars do, and a 2027 forecast of clipping by
circuit is not made; a forecast of the direction of change may still be.

Results (scripts/hindcast_2026.py, results/fia_fix_calendar_h; 16 races are in both tables,
Australia is not in the re-based detector run):
- Y1 held: Spearman 0.79 over 16 races. The optimum ranks circuits by how much real cars lose at
  full throttle on their longest straight.
- Y2 not held, 11 of 16. All five misses go one way: the model loses speed where real cars do not
  clip (Monaco 30 km/h against 4% of real laps clipping, Barcelona 25 km/h against 39%, Hungary,
  Bahrain and Singapore 6-7 km/h against 0-40%). Where real cars do clip, the model's drop is 1.6-3
  times theirs (China 44 against 15 km/h, Miami 33 against 15, Japan 74 against 46).
Not established: why. Candidates, untested: real race laps are not lap-time optimal (traffic,
tyre and fuel saving, team energy plans), and the model's longest free run (from v_limit) is not
always the straight the detector measures (Monaco). The model's speed peak is also too late at
every circuit for the original car (S7, finding 8), which fits a model that clips too hard.
Consequence for 2027, as written before: Y1 held, so a forecast of how circuits rank and of the
direction of change may be made; Y2 failed, so the model's absolute clipping is not used as a
forecast. To be re-checked on the certified re-run (results/fia_fix_calendar_c).

## 2026-11-13: 2027 forecast: design, model predictions G1-G3 and the forecast rule, before any run

Rules (FIA 2027 Section C Issue 04, re-read today; Formula 1's table of 10 June 2026 agrees): fuel
energy flow 3150 MJ/h (+5%, ICE 400 to 420 kW), absolute ERS-K power 375 kW (harvesting),
propulsion 300 kW without Overtake in the race (C5.2.8 ii), ES window 4.5 MJ (C5.2.9), recharge
8.5 MJ per lap, reducible to 7 MJ (C5.2.10, worded as in 2026). configs/car_2027.yaml is the 2026
model car with these values; the 2027 aerodynamic changes and Overtake are not modelled.

Unknowns, and how they are handled (scripts/forecast_2027.py):
- The speed-dependent deployment curves are in FIA-F1-DOC-111, not public (searched again today).
  Family: 300 kW up to a taper start of 280, 300 or 320 km/h then the 2026 slope (5 kW per km/h),
  or no taper.
- The super-clip limit for 2027 is not stated: 350 kW (the 2026 value) and 375 kW (the new
  absolute ERS-K power).
- Each circuit keeps its 2026 race recharge limit (the article's wording is unchanged and the 2027
  per-event documents are not public).
That is 8 solves per circuit, 144 in all, with ten bisection steps and the optimality gap recorded.
The 2026 baseline is the certified re-run (results/fia_fix_calendar_c), original car, under the
super-clip cap in force at that circuit's 2026 race. No sector limits in either year.

Model predictions, judged when the runs are in:
G1. Under the 300 km/h curve with 375 kW super-clip, the 2027 lap is faster than the 2026 lap at
    16 or more of 18 circuits.
G2. The full-throttle speed drop on the longest straight (hindcast measure) is lower in 2027 than in
    2026 at 80% or more of the circuits, under every member of the family.
G3. At least 95% of the 144 solves pass the convergence rule with an optimality gap of 0.01 s or
    less.

Forecast rule (rule R), fixed now and applied unchanged to the runs (forecast_2027.py --forecast):
- A circuit gets a direction forecast, "less" or "more" full-throttle speed loss in 2027 than in
  2026, only if all 8 solves converge and the change has the same sign under all 8; otherwise
  "no forecast".
- Circuits are ranked by the median 2027 drop over the 8 solves.
- Only the ranking and the directions are forecast, not sizes: the hindcast showed the model ranks
  circuits well (Y1) but misjudges how much real cars clip (Y2).
The resulting table is to be frozen, and registered with a timestamp outside GitHub, before the
first 2027 race. Judged on 2027 races with the same detector and settings
(multi_race.py --rebase), circuits measured in both years:
F-a. The observed change in median full-throttle drop has the forecast sign at 70% or more of the
     circuits with a direction forecast.
F-b. Spearman between the forecast 2027 ranking and the observed 2027 median drop is 0.6 or more.

## 2026-11-14: Related work found this year, added to the README

A search for 2026 work on F1 energy management found two papers not yet cited, read before
adding them: Saxena (SSRN 7045379, 26 June 2026), joint optimisation of active aerodynamics and
deployment for a 2026 qualifying lap by direct collocation (CasADi, IPOPT); and Nguyen and
Pulsipher (arXiv 2608.27707, University of Waterloo), a generalized disjunctive programming method
paper whose case study is a 2026-rules minimum-lap-time problem at Suzuka with four powertrain
modes, solved as a nonconvex MIQCP with Gurobi (best laps 92.24 and 93.85 s at 2.2% and 3.7% MIP
gaps). As far as Saxena's abstract and Nguyen and Pulsipher's case study say, neither uses per-event race
recharge limits, real telemetry or a comparison with real laps (Saxena's full text was not
reachable); Kleisarchaki (arXiv 2603.01290), already cited, remains the closest. Their numbers are on
their own models and are not comparable with ERS-Lens lap times.

## 2026-11-14: Certified re-run: K1-K3, G1-G3, the hindcast again, and the 2027 forecast

Run: scripts/kaggle_rerun_certified.md at commit 07bf71d, two T4s, about 6.5 hours; results in
the *_c folders and results/forecast_2027_a and _b, logs in results/rerun_c_logs. No run failed.

K1 held: 535 of 538 DP solves (99.4%) pass the convergence rule with a proven optimality gap of at
most 0.01 s (largest 0.015 s, high-drag car). The 48 Strategy Lab rows without a gap are the
simple-rule and gradient-optimiser rows, which have no DP bound.

K2 not held: four verdicts differ from the *_h runs.
- F4 (super-clipping energy never steps down by more than 0.05 MJ as the cap rises) 4 of 4 to 3 of
  4: China goes from 1.628 MJ at 300 kW to 1.572 MJ at 350 kW, a step of 0.056 MJ, with laps of
  89.224 and 89.221 s.
- Low-drag car: S2 not held to held (China's sweep 21 to 26 of 27 cars clipping); S1 with the
  per-race limits held to not held (Australia's clip ratio 0.07 to 0.58, laps 77.887 and 77.894 s).
- High-drag car: S3 with the per-race limits not held to held (Miami without the taper, clip ratio
  0.79 to 0.07, laps 88.187 and 88.185 s).
Every change is a choice between two strategies whose lap times differ by less than 0.01 s, one
clipping at the speed peak and one not, or one moving 0.06 MJ more energy into super-clipping. The
optimality gap bounds lap time, not the strategy: where the lap-time landscape is this flat, the
optimum's binary features (does it clip, which harvest source it uses) are not determined by the
model. All other verdicts are unchanged; C1 is still 15 of 18 but the three circuits without more
super-clipping energy are now Monaco, Singapore and Spain (Bahrain's solve no longer misses).
Consequence: in the paper and README, binary clip verdicts at single solves are reported with this
caveat, and claims rest on counts across circuits, cars and caps.

K3 not held: the United States is 0.0014 s slower under 350 kW than under 250 kW, with a proven gap
of 0.0069 s on the 350 kW solve; the difference is inside the bound and is not evidence either way.
Every other circuit is as fast or faster under 350 kW (C3 with its 0.02 s tolerance holds, 18 of 18).
A prediction with zero tolerance was stricter than the certificate can support.

Hindcast on the certified runs (Y1, Y2), with the corrected whole-straights detector run
(results/multi_rebased_mid): unchanged, Spearman 0.79 and 11 of 16.

2027 predictions:
- G1 held: under the 300 km/h curve with 375 kW super-clipping, the 2027 lap is faster at 16 of 18
  circuits, by up to 0.62 s (Italy); Monaco (+0.110 s) and Hungary (+0.037 s) are slower, where the
  300 kW deployment cap costs more than the extra engine power gives.
- G2 not held: the speed drop on the longest straight is lower in 2027 at 17 of 18 circuits if the
  taper starts at 280 km/h, but at only 6 to 8 of 18 under the other three curves. Whether 2027 cars
  slow less on the straights depends mostly on the unpublished DOC-111 curve.
- G3 held: 144 of 144 solves converge with a gap of at most 0.0073 s.

Forecast by rule R (results/forecast_2027.csv): a direction holds across all 8 solves at 7 of 18
circuits: less full-throttle speed loss on the longest straight at Italy, Azerbaijan, Canada, the
Netherlands, Barcelona and the United States; more at Singapore. The other 11 get no direction. The
ranking by median 2027 drop starts Japan, Britain, Australia, China, Spain and ends Bahrain, the
United States, Hungary. Not yet frozen or registered outside GitHub.

## 2026-11-14 (later): The hindcast's model measure included braking; Y1, Y2, G2 and the forecast re-judged

Found while looking for the model's weakest point: at Monaco the optimum "lost 30 km/h" on its
longest corner-free run while super-clipping no energy at all. The model quantity written for Y1-Y2
(2026-11-13) was the speed lost from the run's peak to the run's end, and the run, defined by the
corner speed limits, ends at the corner itself, so the drop included braking for it. The observed
quantity (drop_kmh_median) stops at the end of full throttle. The two sides measured different
things at 7 of 16 races (China, Japan, Miami, Monaco, Belgium, Spain, Singapore); the straights are
the same on both sides (lengths equal at every race).

Fix: hindcast_2026.drop_from_profile now stops where the solver's car stops accelerating below its
braking envelope (jaxsim._step's accel), rebuilt from the saved profile; every car has the same
brake parameters. No threshold: a 1 g deceleration cut gives the same numbers, 0.8-2.5 g gives
Spearman 0.58-0.64. Test: tests/test_hindcast.py (Monaco's run ends under braking and its drop is 0).
The 2027 forecast reads its drops through the same function (forecast_2027.remeasured), from the
saved profiles, so no solve is repeated.

This changes a definition written before the comparison, after its result was seen. Both are kept:
the verdicts as first defined were Y1 held (0.79) and Y2 not held (11 of 16); the README and paper
use the corrected comparison and say so.
- Y1 not held: Spearman 0.58 over 16 races.
- Y2 held: 13 of 16. The model clips at Barcelona, Bahrain and Hungary, where fewer than half of
  real laps clip. Where real cars clip, the model's drop is 0.6-1.4 times theirs at China, Japan,
  Miami, Spain and the United States, and 1.9-7 times at Canada, Azerbaijan, Belgium, Italy, Austria
  and the Netherlands (median 1.9).
- G2 not held: lower in 2027 at 14-17 of 18 circuits; only no-curve with 350 kW is below 15 (14).
- Rule R applied unchanged to the corrected drops: less full-throttle speed loss at 14 circuits
  (Australia, China, Japan, Miami, Canada, Barcelona, Spain, Hungary, Britain, Belgium, the
  Netherlands, Italy, Azerbaijan, the United States), no direction at Austria, Bahrain, Singapore
  and Monaco, more nowhere.
- The Y1 entry's own consequence applies: with Y1 failed, no forecast of clipping by circuit is
  made. The ranking is removed from forecast_2027.csv and F-b is withdrawn before any 2027 data; F-a
  stands. The forecast is still not frozen.
Consequence for the paper: the model is used only for the direction in which a rule moves
super-clipping, which is how Sections 6 and 8 already read it.

## 2026-11-14 (later): Lift-and-coast as a choice: design and predictions, before any code

Why: the solver has two ways to harvest, super-clipping at full throttle and harvesting on the
braking curve. It has no lift-and-coast: at every point the car is either accelerating at full
throttle or on its braking envelope. In 2026 lift-and-coast is the other main way to harvest
(350 kW, throttle off, active aero closing), and the FIA's Miami change (super-clip limit 250 to
350 kW) was argued for as a way to replace it (McLaren's Stella before the season; Russell, The Race,
2026-04-20: "the minus-350kW super clip ... is going to avoid a lot of lift-and-coast"). Race reports
describe cars super-clipping and then lifting before braking (Autosport). Without the option, the
model cannot show the trade the rule was aimed at, and it may over-clip because super-clipping is
its only full-straight harvest. Checked first: the two 2026 optimisation papers in the README do not
model it (Nguyen and Pulsipher: modes clip, ICE, boost, regenerative braking, no coasting, no real
telemetry); nothing in this repository mentions it.

Design (jaxsim._step, the CUDA kernel and its NumPy twin, identically):
- Four new commands, lift-and-coast with MGU-K harvest h of 75, 150, 250 kW and the car's MGU-K
  power (350 kW in 2026), encoded below COAST_BASE so every existing command is unchanged.
- Throttle off: no engine power, no deployment, corner-mode drag (active aero closes on lifting),
  harvest min(h, the MGU-K harvest limit at that speed, the recharge room). Engine braking ignored.
- If coasting would leave the car above its braking envelope, the command acts as braking does now.
- Off by default (CarParams.lift_coast = False), so every existing result reproduces; on with
  --lift-coast. A new output, coast_w, is the power harvested while coasting; the hindcast's full-
  throttle condition excludes coasting points.
Runs (Kaggle, ten bisection steps, gap recorded): the 18-circuit calendar under 250 and 350 kW,
original car, race recharge limits (results/fia_fix_calendar_lc), and the 144 2027 solves
(results/forecast_2027_lc_a, _b). Four-circuit three-car runs and the Strategy Lab are not re-run.

Predictions:
LC0. With lift_coast off, laps and profiles are identical to the current solver; with it on, no
     lap is slower than without by more than the two solves' proven gaps added (more choices).
LC1. Under 250 kW, the optimum harvests at least 0.05 MJ per lap by lift-and-coast at 6 or more of
     the 18 circuits.
LC2. Of the circuits where it does under 250 kW, lift-and-coast energy is lower under 350 kW at
     80% or more (the effect the change was argued for).
LC3. Super-clipping energy is still higher under 350 kW at 80% or more of circuits (C1 survives).
LC4. Hindcast, same 16 races and the full-throttle measure: (a) the median ratio of model to real
     drop at races where at least half of real laps clip falls below 1.5 (1.9 without the option),
     and (b) Spearman between model and real drop is 0.6 or more.
Model choice for the 2027 forecast, fixed now: if LC4(a) holds, the forecast to be frozen comes
from the lift-and-coast runs by rule R unchanged; otherwise from the current runs.
Out of sample: Mexico City and Sao Paulo (raced, their race telemetry not yet opened), Las Vegas
(21 Nov) and Qatar (29 Nov). Their tracks come from qualifying laps and their recharge limits from
the FIA's documents. A real-data lift-and-coast detector, the out-of-sample protocol and their
predictions will be written here before either is run on any race.

Implementation, before any real run: jaxsim._step, the CUDA kernel and its NumPy twin as designed;
tests/test_lift_coast.py (physics of one coasting step, the MGU-K cap, fall-back to braking at the
envelope, existing commands untouched) and tests/test_cuda_dp.py now run with and without the
coast commands. LC0's first half checked on the demo circuit against the code at e432725: commands,
speeds, lap time and harvest price are bit-identical with the option off. The GPU run repeats the
check on Canada at 350 kW against results/fia_fix_calendar_c. A coarse demo smoke test (not a
result) used lift-and-coast under 250 kW and much less of it under 350 kW. Runs:
scripts/kaggle_lift_coast.md.

## 2026-11-14 (night): Lift-and-coast results: LC0-LC3 held, LC4 not held

Kaggle run of scripts/kaggle_lift_coast.md at 3b65844: results/fia_fix_calendar_lc (36 solves),
results/forecast_2027_lc_a, _b (144), results/lc0_check, logs in results/lift_coast_logs. Every
solve converged and all 180 are proven within 0.01 s (largest gap 0.0066 s).
- LC0 held. With the option off, Canada at 350 kW on the GPU gives the same lap as
  fia_fix_calendar_c to the last digit (difference 0.0). With it on, no lap is slower than without:
  laps are 0.000-0.334 s faster (Italy under 250 kW the most).
- LC1 held, 17 of 18: under 250 kW the optimum harvests 0.15-1.71 MJ per lap by lifting and coasting
  everywhere except Monaco, above 1 MJ at Australia, Austria, Barcelona, Belgium, Britain, Canada,
  the Netherlands, Italy and Japan.
- LC2 held, 17 of 17: under 350 kW lift-and-coast energy is lower at every circuit that used it, by
  12-49% (median 31%); summed over the 18 circuits it falls from 14.5 to 9.8 MJ while super-clipping
  rises from 31.9 to 42.2 MJ. The change moved harvesting from coasting into super-clipping, as it
  was argued for, but did not remove lift-and-coast: 0.08-1.26 MJ per lap remains.
- LC3 held, 17 of 18 (C1 was 15 of 18 without the option; Monaco has neither).
- LC4 not held. (a) Median ratio of model to real drop where real cars clip: 1.64 (1.9 without
  the option; the bar was below 1.5). (b) Spearman 0.587 (0.58 without; the bar was 0.6). Y2-style
  agreement 13 of 16, unchanged. The model still over-states the drop most at Barcelona, Austria,
  the Netherlands and Italy, and now under-states Japan (20.6 against 46 km/h).
- Model choice for 2027, as fixed before the run: LC4(a) failed, so the forecast to be frozen comes
  from the current runs (results/forecast_2027.csv). As a check, rule R on the lift-and-coast runs
  (results/forecast_2027_lc.csv, baseline fia_fix_calendar_lc) gives the same direction at all 18
  circuits: the forecast does not depend on whether the model can lift and coast.
Consequence: the same-circuit experiment's conclusion on super-clipping (C1, LC3) holds with the
option; its sizes, and the lap gains of finding 9, are for a car that cannot lift and coast and are
reported as such. The real-data side (does the change show in real cars' lifting?) is next: a
detector and its predictions are written before it is run.

## 2026-11-14 (night): Real lift-and-coast: detector and predictions, before looking

The per-lap files of the 16 races (results/multi_rebased_mid/R/*_per_lap.csv) already hold, for
the longest straight, lift_before_brake_m (from the end of full throttle to the first brake
sample) and lift_min_throttle (lowest throttle in between). Until now they were used only as a
filter (abstract_figure.py drops laps above 60 m; derate_analysis.py's partial-lift count on early
Miami data); no lift-and-coast measure across races has been computed or looked at.

Detector, fixed now: a clean race lap lifts and coasts on the longest straight if
lift_before_brake_m >= 60 m and lift_min_throttle <= 20%. 60 m is the project's existing cut: at
the ~4 Hz telemetry rate a car at 300 km/h covers about 22 m per sample, so shorter gaps can be
sampling alone; 20% allows for throttle-sensor noise on a closed throttle. Per race: lift_share,
the share of clean laps that lift and coast. scripts/lift_real.py.

Predictions:
RL1. Where: the model's lift-and-coast energy per lap (fia_fix_calendar_lc, each race under its own
     cap: 250 kW for China and Japan, 350 kW from Miami) ranks the 16 races as real lift_share does,
     Spearman >= 0.5.
RL2. Mechanism, inside each race (no circuit confound): laps that lift and coast lose less speed at
     full throttle than laps that do not (median flat_out_drop_kmh lower) at >= 70% of the races
     with at least 10 laps of each kind.
RL3. Not a test, reported only: lift_share at the two pre-Miami races against the post-Miami
     median. Two races on different circuits cannot separate the rule from the circuit.
Out of sample (Mexico City, Sao Paulo, Las Vegas, Qatar; nothing of their race telemetry opened):
tracks from their qualifying laps, recharge limits from the FIA's documents, the current model (no
lift-and-coast) for the drop and the lift-and-coast model for lifting, both at 350 kW.
O1.  The model's clip verdict (drop >= 3 km/h) matches real cars' (clip_share >= 0.5) at >= 3 of 4.
O2.  The lift-and-coast model's coasting energy ranks the four races as real lift_share does, with at
     most one adjacent swap.

Correction to the detector, the same night, after one run of it: every race came out with no
lifting lap, which is impossible by construction. In lap_quality the "brake point" is the first
sample with throttle below 20% or the brake on, so lift_before_brake_m ends where the throttle
closes and lift_min_throttle is never below 20 (its minimum over 8036 laps is exactly 20.0): the
columns measure a part-throttle lift, and cannot see a coast. Looked at: only that every lap failed
the detector and the two columns' ranges; nothing about coasting, which these files do not hold.
New measure: coast_before_brake_m (and _s), from the first sample after the flat-out run with the
throttle below 20% and no brake, to the first brake sample; 0 if the brake comes first
(derate_analysis.coast_before_brake; tests/test_lift_real.py). A lap lifts and coasts if it is
60 m or more. RL1-RL3, O1 and O2 stand unchanged with this measure. It needs the raw telemetry,
so the 17 races are re-run on the laptop (multi_race.py --rebase into results/multi_rebased_mid);
every existing column must come out unchanged, which checks that the re-run is the same run.

## 2026-11-14 (night): Real lift-and-coast on the longest straight: RL1, RL2 not held; RL4 written

The 17 races re-run from OpenF1 on the laptop (multi_race.py --rebase, ERSLENS_SOURCE=openf1):
race_summary.csv byte-identical to the committed one and every earlier per-lap column identical in
all 17 files; only coast_before_brake_m and _s are new. (A first attempt with the default FastF1
source was discarded unused: F1's archive needs a subscription since October, 8 races failed and
the cached 10 differed from the OpenF1 run.)
- Real cars almost never lift and coast before the brake at the end of the longest straight:
  1-10% of clean laps at every race (median coast 0 m at all 16), before Miami (China 6%,
  Japan 3%) and after (median 4%). RL3, reported only: no visible difference.
- RL1 not held: Spearman -0.01 between the model's lift-and-coast energy per lap and real
  lift_share. RL2 not held: lifting laps lose less at full throttle in 7 of the 11 races with 10 or
  more laps of each kind (64%; bar 70%).
- Found after the verdicts, from the model's own profiles: the model barely coasts on the longest
  straight either. Its share of lift-and-coast energy there is 0% at 14 of 16 races (Azerbaijan 14%,
  Japan 1%); it coasts into the braking zones of other straights. So RL1 as written compared the
  model's whole lap with real cars' longest straight. On that straight the model and real cars
  agree: neither lifts and coasts; both super-clip. The verdict stands as written.
RL4, written before any whole-lap real measure exists: per clean race lap, lap_coast_m is the
distance summed over every brake application on the lap of throttle below 20% with no brake
immediately before it, counting only stretches of 60 m or more. Per race, its median over clean
laps. RL4: the model's lift-and-coast energy per lap ranks the 16 races as real median lap_coast_m
does, Spearman >= 0.5. Same model runs and caps as RL1.

## 2026-11-14 (night): Whole-lap real lift-and-coast: RL4 not held; O2 withdrawn

Laptop re-run with lap_coast (patch 0064): race_summary byte-identical and every earlier per-lap
column identical; lap_coast_m and lap_coast_events are new.
- RL4 not held: the median of lap_coast_m is 0 m at all 16 races, so the real side has no ranking
  and the Spearman is undefined.
- Described, not tested: a clean race lap coasts 60 m or more into a braking zone on 9.3% of laps
  over all 17 races (3-23% by race; Britain, 18 laps, 39%), and such a coast is short, 64-91 m
  median by race (about a second). Real 2026 race laps harvest by super-clipping, not by
  lift-and-coast; the model with the option would coast 0.1-1.7 MJ per lap, which real cars do not.
  This agrees with LC4 (the option did not bring the model closer to real cars) and with the
  model choice already fixed for 2027.
- Limit: at about 4 Hz, coasts shorter than 60 m (under about 0.7 s at 300 km/h) cannot be told from
  sampling, so short lifts are not counted; the statement is about coasts of a second or more.
- Seen after the fact and not tested: the two pre-Miami races have the highest shares of coasting
  laps among the 16 (China 23%, Japan 18%; Miami 16%; the other 13 races 3-13%). Two races on two
  circuits cannot separate the rule from the circuit, so this is reported as an observation only.
- O2 withdrawn before any out-of-sample data: with real coasting close to zero at every race, a
  ranking of four races by it would be noise. O1 stands.

## 2026-11-14 (night): Out-of-sample protocol, fixed before any data of these races is opened

Race recharge limits (without Overtake), from the FIA's Power Unit Information documents as
reported: Mexico City 8.5 MJ (9 with Overtake; SomersF1 document cache, Scuderiafans); Sao Paulo
8 MJ (8.5 with Overtake; Scuderiafans). Las Vegas and Qatar: taken from their documents when
published, before their races.

Sao Paulo is dropped from O1 before any of its data is opened: its qualifying was wet (race
reports), and the model's track is built from the fastest qualifying lap, so its corner speeds would
not be a dry car's; its race also started wet (Overtake enabled only from lap 23). O1 now covers
Mexico City, Las Vegas and Qatar and is held if the model's clip verdict matches real cars' at 2 or
more of the 3 (the bar was 3 of 4; with three races the nearest bar is 2 of 3).

Procedure, per race: (1) the track from its qualifying session only (export_tracks.py, OpenF1);
(2) the race recharge limit added to configs/rules_2026_races.yaml with its source; (3) the current
model (no lift-and-coast) solved at 350 kW with the original car, ten bisection steps; (4) its
full-throttle drop and clip verdict (drop >= 3 km/h) written here, with the commit, before (5) the
race is measured (multi_race.py --rebase, OpenF1) and the verdict judged (clip_share >= 0.5).

## 2026-11-15: O1 prediction for Mexico City, before its race is opened

Kaggle, commit 6da54b6, current model (no lift-and-coast), original car, 350 kW, race limit 8.5 MJ,
track from qualifying: lap 76.254 s, converged, proven gap 0.000 s; super-clipping 0.41 MJ over
1.71 s (longest stretch 0.21 s); full-throttle drop on the longest straight 0.86 km/h.
Prediction: no clipping, i.e. fewer than half of real clean race laps clip (clip_share < 0.5).
Caveat, written now: the model's air density is sea level's, and Mexico City is about 2,240 m up,
with thinner air for drag and for the engine alike; the model was not changed for it, so this race
also tests the model where it is known to be least like the real car.
Next: multi_race.py --rebase on Mexico City only, into results/oos_real, OpenF1.

Mexico City result (race measured after commit cc0cb97 held the prediction; results/oos_real):
625 clean laps from 20 drivers; 18% of them clip (clip_share 0.18), median full-throttle drop
1.0 km/h. The model predicted no clipping with a drop of 0.86 km/h: verdict correct, and the size
close. Same straight on both sides: 1245 m in the solver's frame (the track file is cut at the
start line, which splits it; the solver's profile re-cuts at the slowest corner). O1 so far: 1 of 1.
Also recorded: 36% of Mexico's clean laps coast 60 m or more into a braking zone, more than any of
the 16 earlier races; not a test (O2 was withdrawn).

## 2026-11-15: Audit of README, site and log against the results

Corrections, none changing a verdict:
- README Limitations still called the FIA's 250 kW sectors "the next step"; finding 11 models them.
  Added: sea-level air density at every circuit (Mexico City is about 2,240 m up), the car of
  findings 8-12 cannot lift and coast, and real coasts under about 0.7 s are invisible at ~4 Hz.
- Over-claim withdrawn: the entry above says "Real 2026 race laps harvest by super-clipping". The
  real-data detectors see speed lost at full throttle and coasting; they cannot separate
  super-clipping from deployment fading. What was measured: real race laps rarely lift and coast,
  and on long straights they slow at full throttle. README worded accordingly.
- The FIA-fix page said real laps had not been tested; it now points to findings 8 and 13. Site
  footers name OpenF1 as well as FastF1.
- README: a short summary at the top; the Mexico City out-of-sample result in finding 8; the
  17-race OpenF1 command, hindcast_2026.py, forecast_2027.py and lift_real.py in Reproduce and
  Repository.
The 2027 forecast to be frozen: results/forecast_2027.csv, SHA-256
73961e978a2a3e79e6903a5a1f8e2e500639a987573defde0bcfe699520f310f, tagged forecast-2027-v1 on GitHub
(and registered on OSF) before the first 2027 race. tests/test_forecast_2027.py checks the hash.

## 2026-11-15: 2027 forecast frozen in three places

Git tag forecast-2027-v1 (commit 201ef36, 01:00 IST); GitHub release archived by Zenodo,
DOI 10.5281/zenodo.24238738 (all versions: 10.5281/zenodo.24238737); public OSF registration
https://osf.io/fh6mx (Open-Ended, registered 10:19 IST, project https://osf.io/wm8p7), whose
description and summary give the SHA-256 of results/forecast_2027.csv and the test, F-a. OSF was
still archiving the project's files into the registration when this was written.

## 2026-11-16: Why does the optimum lose more speed than real race cars? Qualifying test, before any run

The open weakness: against race laps the model clips where real cars clip at 13 of 16 races but
does not rank circuits (Spearman 0.58), and at six circuits its drop is 1.9-7 times too large.
Two things in the model are a qualifying lap's, not a race lap's: its track (corner speeds from the
fastest qualifying lap) and its car (calibrated on pole laps, qualifying fuel). One thing is a race
lap's: the lap must end at the charge it started with. A real qualifying push lap starts on a
battery filled on the out-lap and may finish empty. So the model is neither session's lap. Idea:
solve each session as it is driven, and compare each with its own real laps.
- Race lap (exists): race recharge limit, charge-neutral. results/fia_fix_calendar_c.
- Push lap (new): qualifying recharge limit, battery full at the start, free at the end
  (solve_refined(terminal=False, soc0_frac=1.0); fia_fix.py --push-lap). Assumptions stated: a full
  battery at the line, and the lap treated as periodic (it starts at the slowest corner at that
  corner's speed, not at the line).
- Control: qualifying limit but charge-neutral (fia_fix.py --quali-rules), to separate the limit's
  effect from the battery's.
Real side: multi_race.py --rebase --session Q on the 17 races from OpenF1 (results/quali_real):
laps within 107% of the session's fastest, the same detector and the same straight as the race.
Checked first: no qualifying comparison with the model exists. Disclosure: in October the older
detector (straights cut at the line) was run on qualifying for seven early races, five usable
(China, Miami, Canada, Austria, Belgium: 94-100% of laps clipping); those shares were seen, their
speed drops were not compared with anything, and the other twelve races were never opened.

Predictions (model drop = full-throttle speed loss on the longest straight, as in the hindcast;
each race under its own cap; a race counts if its qualifying has 10 or more clean laps):
QL1. Push-lap model against real qualifying: Spearman >= 0.6 between model and real median drop.
QL2. Its size: where half or more of real qualifying laps clip, the median ratio of model to real
     drop is between 0.67 and 1.5 (the race comparison gave 1.9).
QL3. The battery matters, not just the limit: the push-lap model's Spearman with real qualifying is
     higher than the charge-neutral control's.
QL4. Session contrast, the sharpest test: at races where real qualifying and race median drops
     differ by 2 km/h or more, the sign of (push-lap model - race-lap model) matches the sign of
     (real qualifying - real race) at 70% or more.
If QL1 and QL2 hold, the README says the model is a qualifying-lap model and reports the race gap
as the difference between sessions. If they fail, the gap is not the session and is reported as
unexplained. Either way finding 8 gains the result.

Implementation, before any real run: solve_refined(terminal=False) and fia_fix.py --push-lap /
--quali-rules; profiles now save the charge trace; scripts/quali_test.py prints QL1-QL4 by the
bars above; tests/test_push_lap.py. Demo smoke test (coarse, not a result): the push lap starts at
4.0 MJ, ends at 0.87 MJ, is 0.33 s faster than the charge-neutral lap and super-clips less.
Runs: scripts/kaggle_quali.md (model) and multi_race.py --session Q on the laptop (real).

## 2026-11-16 (evening): Qualifying test: QL1-QL3 not held, QL4 held

Runs at 3a03e22: results/quali_push and results/quali_neutral (36 solves each, all converged;
push laps all proven within 0.001 s, the control 34 of 36 within 0.01 s, largest 0.039 s), logs in
results/quali_logs; real qualifying in results/quali_real (17 races from OpenF1). Qualifying has
few clean laps in the OpenF1 tables: 11 races reach the 10-lap bar written beforehand (Canada,
Monaco, Barcelona, Austria, Belgium, Hungary, the Netherlands, Italy, Azerbaijan, Bahrain, the
United States); China, Japan, Miami, Spain and Singapore have 2-6 and Australia and Britain none.
- QL1 not held: push-lap model against real qualifying, Spearman 0.45 over 11 races.
- QL2 not held: median ratio of model to real drop 1.94 where half or more of qualifying laps clip
  (4 races); the race comparison gave 1.9. The size error is not the session's.
- QL3 not held: the charge-neutral control ranks qualifying better (0.60) than the push lap (0.45).
- QL4 held, 6 of 7: where real qualifying and race drops differ by 2 km/h or more, the model moves
  the same way. Real qualifying laps lose less speed than race laps at Canada, Austria, Belgium,
  Italy and Bahrain and so does the push lap against the race lap; at Azerbaijan both lose more.
  The miss is the United States (real qualifying 15 against 8 km/h in the race; model 9.1 and 11.1).
Reported, not tests: the push lap loses less than the race lap at 9 of 11 circuits and real
qualifying less than the race at 7 of 11 (2 equal). Its clip verdict (drop >= 3 km/h) matches real
qualifying (half or more of laps clipping) at 7 of 11 (control 6). It is 0.00-2.13 s faster than
the control (median 0.68 s). On the 7 races the detector's own filter marks usable: Spearman
0.67, ratio 2.57, control 0.73, QL4 4 of 4; the verdicts above are by the bar as written.
Conclusion, as fixed beforehand: QL1 and QL2 failed, so the gap between the optimum and real cars
is not explained by the session and stays unexplained. What the test adds: the direction of the
difference between a qualifying lap and a race lap is right (QL4), which is the same kind of
statement the project already rests on, a direction and not a size. Candidates not tested: the
car's calibration at high speed, a battery not full at the line, deployment held back by teams.

## 2026-11-16 (night): Rule checker page

site/rules.html: any two of 14 solved rules compared at the 18 circuits (2026 race lap under 250
and 350 kW, with and without lift-and-coast; qualifying push lap under both; 2027 under four speed
curves and two limits), on speed lost at full throttle, super-clipping energy, lift-and-coast energy
and lap time, with real laps beside a rule only where real cars ran that session under that limit.
Built from committed results only (scripts/export_rules.py, 30 kB, every solve proven within
0.01 s); tests/test_export_rules.py checks it against LC2 and C1 and that the published file is
current. No new result: the page's trust note states that the model gets directions right and
sizes wrong. Checked in a browser at desktop and phone widths; no script errors.

## 2026-11-17: Uncertainty on the main counts, added after the runs

Not a new test and no verdict changes: the pass marks above were fixed before each run, and these
figures were computed afterwards as description (scripts/paper_numbers.py, from committed results,
no GPU). Two-sided sign tests against an even chance, with exact 95% intervals on the share:
C1 15 of 18, p = 0.008 (0.59-0.96); LC2 17 of 17, p < 0.001 (0.80-1.00); Y2 13 of 16, p = 0.02
(0.54-0.96); QL4 6 of 7, p = 0.13 (0.42-1.00), so seven races cannot be told from chance.
Bootstrap 95% intervals over races (10,000 resamples, seed 0): Y1 Spearman 0.58 (0.10 to 0.86),
QL1 0.45 (-0.20 to 0.88); both intervals are wide and include the 0.6 pass mark. Circuits share
one car model, so they are not fully independent and the sign tests are generous.

## 2026-11-18: Air density by circuit, predictions before any run

The model uses sea-level air density (1.20 kg/m3) at every circuit, which the README lists as a
limitation. The track files already hold each circuit's height above sea level (from OpenF1 position
data, mean over the lap). Change under test: density scaled by the standard-atmosphere ratio
(1 - 2.25577e-5 h)^4.25588 for the circuit's mean height h, nothing fitted, no weather. The ratios
are 0.93 at Austria (747 m), 0.93 at Spain (731 m), 0.96 at Belgium, 0.98 at Barcelona, Hungary,
Britain and Italy, 0.99 or more at the rest, and 0.80 at Mexico City (2,227 m). Not changed: engine
power (the combustion engine loses power with height, by an amount the turbocharger partly makes up and
which no source here gives, so it stays out) and temperature.
Run: fia_fix.py --altitude, original car, 250 and 350 kW, the 18 circuits plus Mexico City, into
results/fia_fix_calendar_alt; judged with hindcast_2026.py exactly as Y1 and Y2 were.
Expectation, stated honestly: the change is under 7% at every hindcast circuit, so it should move
little. What would be informative is that it does not rescue Y1.
- D1: at Austria and Spain (the highest circuits in the hindcast) the model's full-throttle speed
  drop is not larger than in results/fia_fix_calendar_c (thinner air, less drag, less clipping).
- D2: Y1 changes by less than 0.05 either way (Spearman against the certified 0.58); if it rises to
  0.6 or more it is reported as held with the interval, if it falls it is reported as lower.
- D3: Y2 stays 13 of 16: no verdict flips.
- D4: Mexico City, now with density 0.80 of sea level: still no clipping, defined as super-clipping
  under 1 MJ a lap and a full-throttle drop under 1.5 km/h (real cars: 1.0 km/h, model before: 0.86).
Any miss is reported. Not a result: runs not started.

## 2026-11-18 (later): Air density by circuit, D1-D3 judged, D4 not yet run

Kaggle, commit c2a2db7, original car, 18 solves (9 circuits at 250 and 350 kW) on each GPU; every
hindcast circuit solved, judged with hindcast_2026.py --altitude against results/fia_fix_calendar_c.
- D1 held: Austria full-throttle drop 29.1 -> 27.8 km/h, Spain 10.7 -> 7.2; neither larger.
- D2 held: Y1 Spearman 0.579 -> 0.596, a change of 0.016 (limit 0.05). Still under the 0.6 bar, so
  Y1 stays not held. Density does not explain the ranking failure.
- D3 held: Y2 still 13 of 16, the same three misses (Barcelona, Bahrain, Hungary).
- D4 not run: the Mexico City solve failed before starting because the guide's command wrapped the
  circuit name in a second pair of quotes (a fault in scripts/kaggle_altitude.md, not in the model).
  The guide is corrected; D4 stands as written and is judged when that solve is run.
Largest moves: Belgium 31.1 -> 26.2 km/h, Italy 37.8 -> 34.7, Spain 10.7 -> 7.2. Real cars: 12, 8, 12.
Spain moves away from the real value; Belgium and Italy toward it, by little.

## 2026-11-18 (evening): D4 judged, air density by circuit finished

Mexico City, density 0.80 of sea level, 350 kW, original car, Kaggle commit c2a2db7: lap 75.838 s,
converged, proven gap 0.000 s; super-clipping 0.00 MJ over 0.00 s; full-throttle drop on the
longest straight 0.0 km/h (measured by hindcast_2026.drop_from_profile with the altitude car; the
profile file itself was not kept, only the printed value and the runs row, results/fia_fix_calendar_alt_mex/runs.csv).
- D4 held: super-clipping under 1 MJ and drop under 1.5 km/h. Real cars: 18% of laps clip, drop 1.0
  km/h. The model's 0.0 is below the real 1.0 where the sea-level run gave 0.86 (0.41 MJ): the size
  is not closer, the verdict the same.
Conclusion: D1-D4 all held; Y1 unchanged in verdict (0.596, bar 0.6). Air density by circuit is kept
as an option (--altitude), not made the default, since no verdict changed and the older runs
and the frozen 2027 forecast were made without it.

## 2026-11-18 (night): Is the size error the car? Predictions before any run

What is known: at the six circuits where the model's full-throttle speed drop is 1.9-7 times the
real one, the cause is unexplained. Tested and not the cause: the session (QL2, 1.94), lift-and-coast
(LC4(a), 1.64, not under 1.5), air density (D1-D3, 2026-11-18), the speed-grid ceiling and the
MGU-K taper (S3, taper is in the FIA text). Untested: the car itself. The hindcast uses the original
car (drag 0.95, combustion power 400 kW, both estimates). The pole-lap fit fixes only a combination
of drag and power, so two calibrated cars sit at the ends of that ridge (configs/car_2026_q_low.yaml:
drag 1.00, 310 kW; configs/car_2026_q_high.yaml: drag 1.35, 400 kW) but were never put through the
16-race hindcast.
Run: fia_fix.py --cars low high --caps 250 350 on the 16 hindcast circuits, race rules, no
lift-and-coast, no altitude (same conditions as results/fia_fix_calendar_c); judged with
hindcast_2026.py --car low|high. Ratio = median over races where at least half of real laps clip of
model drop / real drop (original car: 1.9).
Expectation, stated honestly: I do not know the direction; the ridge was fitted to lap times only.
More likely than not these fail, which would close the car as an explanation inside this family.
- S1: low car, ratio at most 1.5.
- S2: high car, ratio at most 1.5.
- S3: Spearman between model and real drop 0.6 or more for at least one of the two cars.
- S4: no regression: Y2 (model clips where real laps clip, bar 80%) stays at 13 of 16 or better for
  each car; a car that fails this is not a candidate however S1-S3 come out.
Any miss is reported. Not a result: runs not started.

## 2026-11-18 (night, later): Is the size error the car? S1-S4 judged

Kaggle, commit eb657b3, 16 hindcast circuits at 250 and 350 kW per car, all 32 solves per car pass
the convergence rule (results/fia_fix_calendar_low, results/fia_fix_calendar_high).
| | low car (1.00, 310 kW) | high car (1.35, 400 kW) | original car |
|---|---|---|---|
| Spearman, model vs real drop | 0.66 | 0.76 | 0.58 |
| median model/real drop, races where half or more of real laps clip | 3.30 | 2.97 | 1.90 |
| Y2, model clips where real laps clip | 11 of 16 | 12 of 16 | 13 of 16 |
- S1 not held: low car 3.30 (bar 1.5).
- S2 not held: high car 2.97 (bar 1.5).
- S3 held: 0.66 and 0.76 (bar 0.6).
- S4 not held: Y2 11 and 12 of 16, below 13; both cars fail the no-regression condition, so neither
  is a candidate, as fixed beforehand.
Conclusion: calibrating the car along the pole-lap ridge makes the size error worse (about 3 times,
from 1.9) and costs Y2. Its ranking is better, but under S4 as written that does not make either car
a replacement. Descriptive only, not a test: the largest speed drops of the calibrated cars are 58 and 47 km/h
(the original car's 38), so their ranking gain may come from a larger spread across circuits and is
not read as the model getting circuits right; this was
not predicted and is reported as an observation. Several rankings have now been tried (QL1, LC4(b), D2, S3), so a single
Spearman above 0.6 is not read as evidence.
The size error is not the car's drag and combustion power along the pole-lap ridge. Remaining
untested candidates: a battery not full at the line, deployment held back by teams, slipstream.

## 2026-11-21: O1 for Las Vegas, limits fixed before any of its data is opened

From the FIA's own document (Doc 3, Power Unit Information, published 18.11.26, read as the PDF):
race limit 8.0 MJ without Overtake (8.5 with it), qualifying 6.0 MJ, free practice 8.5 MJ, power
reduction rate 50 kW/s, power-limited distance 4448 m. Added to configs/rules_2026_races.yaml as [9].
Procedure as fixed on 2026-11-14, unchanged: track from Las Vegas qualifying only (export_tracks.py,
OpenF1), current model (no lift-and-coast, no altitude), original car, 350 kW, ten bisection steps;
the full-throttle drop and the verdict (clip if drop >= 3 km/h) written here, with the commit, before
the race is opened. Written now, before the session is looked at: if qualifying is wet, Las Vegas is
dropped from O1 (the Sao Paulo rule) and O1 is judged on Mexico City and Qatar. Not modelled and
stated now: the 50 kW/s reduction rate, and Las Vegas's height (about 620 m, density 0.93 of sea level).

## 2026-11-21: What a megajoule is worth, predictions before any run

The solver's harvest price p (seconds of lap time per MJ of recharge) is the multiplier behind the
optimality certificate T >= J(p) - p B. For a convex problem it is the slope of best lap time against
the recharge limit, so it says what one more MJ of allowance is worth at each circuit, the number the
FIA sets per race. The price is now saved with every solve (price_s_per_mj). Checked once on the
synthetic demo circuit only (quick grid): 0.5 MJ less cost 0.104 s, between 0.5 p(8.5) = 0.078 s and
0.5 p(8.0) = 0.126 s.
Run: fia_fix.py --cars original --caps 350 --recharge-mj 8.5 (results/energy_price_85) and 8.0
(results/energy_price_80), the 18 circuits of the calendar run, no lift-and-coast, no altitude; judged
with scripts/energy_price.py, written before the run.
- EP1, the price is a lap-time value: at each circuit, T(8.0) - T(8.5) lies between 0.5 p(8.5) and
  0.5 p(8.0), each within 0.005 s, with both solves converged, at 16 or more of 18. A miss means the
  DP is not close enough to convex for the price to be read as a slope.
- EP2, the FIA's limits follow the price: at a common 8.5 MJ the median price at the five circuits
  where the FIA set the race limit below 8.5 MJ (Australia, Canada, Austria, Britain 8.0; Italy 7.0)
  is above the median of the other 13, and at least 4 of the 5 are above it. The FIA's reasons are
  not public and may be safety or closing speeds, not lap time, so I expect this less than EP1.
- EP3, the mechanism: Spearman between the price and super-clipping energy, both at 8.5 MJ, 0.6 or
  more.
Las Vegas's price from its O1 solve (at 8.0 MJ) is reported as description, not tested.
Any miss is reported. Not a result: runs not started.

## 2026-11-21 (noon IST): O1 prediction for Las Vegas, before its race is opened

Qualifying was dry (fastest lap 1:33.893 on soft tyres, as reported), so Las Vegas stays in O1.
Track from Las Vegas qualifying only (OpenF1, export_tracks.py, commit 4f2f6b7: 1233 points,
6160 m). Kaggle, T4, commit 4f2f6b7, original car, 350 kW, race limit 8.0 MJ, no lift-and-coast, no
altitude: lap 92.980 s (DP 92.982 s), converged, proven gap 0.0017 s; harvest 7.99 MJ of 8.0;
super-clipping 3.48 MJ over 12.56 s (longest 1.24 s); full-throttle drop on the longest straight
24.1 km/h (hindcast_2026.drop_from_profile). Energy price 0.326 s per MJ (description only).
- O1 prediction for Las Vegas: CLIP (24.1 km/h, threshold 3 km/h). Judged right if real race laps
  clip on half or more of clean laps (clip_share >= 0.5), with the measure used for Mexico City.
Noted before the race, not used to change anything: the fastest qualifying lap was set with a large
slipstream, so the track's speed limits may include a tow; the 50 kW/s reduction rate and the
height (about 620 m) are not modelled. Size is not predicted: the model's drops have been 1.9-7
times the real ones where real cars clip. The profile file stays on Kaggle; the runs row is kept
in results/oos_lasvegas/runs.csv. O1 so far: Mexico City right; Las Vegas and Qatar open.

## 2026-11-21 (afternoon): What a megajoule is worth, EP1-EP3 judged

Kaggle, commit 4f2f6b7, 18 circuits at a common 8.5 MJ and 8.0 MJ, original car, 350 kW; all 36
solves pass the convergence rule (largest proven gap 0.0095 s). results/energy_price_85, _80.
- EP1 held, 18 of 18: half a MJ less allowance cost between 0.5 p(8.5) and 0.5 p(8.0) at every
  circuit. The price can be read as the lap-time value of the FIA's recharge limit.
- EP2 not held, and the other way round: the median price where the FIA set the race limit below
  8.5 MJ is 0.060 s/MJ against 0.242 elsewhere, and 0 of the 5 are above the others' median.
- EP3 not held, also reversed: Spearman between price and super-clipping energy -0.41 (bar +0.6).
Prices at 8.5 MJ, s/MJ: Azerbaijan 0.360, Bahrain 0.345, Belgium 0.336, United States 0.328, China
0.315, Madrid 0.248, Singapore 0.242, Britain 0.153, Miami 0.128, Italy 0.094, Hungary 0.072,
Australia 0.060, Canada 0.057, Barcelona 0.035, Zandvoort, Monaco, Japan, Austria 0.000 (the limit
does not bind: the car cannot use more energy there, so more allowance is worth nothing).
Observation after the run, not a test: the five circuits the FIA gave a lower limit are among those
where the model super-clips most at 8.5 MJ (median 5.45 MJ against 1.83 for the other 13; all five
above 1.83). The FIA's lower limits sit where super-clipping is heavy and an extra megajoule is worth
little, not where energy is scarce. This was not predicted and is not read as evidence; it can be
tested forward only on limits the FIA has not yet published.

## 2026-11-21 (afternoon, later): Predicting the FIA's next limits, rule fixed before any run

From the EP runs (the observation above, not a test): the five circuits where the FIA set the race
limit below 8.5 MJ are those where the model super-clips 4.06 MJ or more at a common 8.5 MJ.
Rule, fixed now: if the model super-clips 4.0 MJ or more per lap at 8.5 MJ, the FIA's race limit
(Overtake not active) will be below 8.5 MJ; under 4.0 MJ, it will be 8.5 MJ or more. On the 18 circuits
it was read from, the rule is right at 15 of 18 (wrong at Belgium, Barcelona and Japan, all 8.5 MJ
with 4.9-5.5 MJ of super-clipping), and the threshold was chosen after seeing them, so 15 of 18 is
not evidence. Already seen and so not tests: Mexico City (0.41 MJ at 8.5 MJ with the sea-level car,
limit 8.5: the rule is right) and Las Vegas (3.48 MJ at 8.0 MJ, limit 8.0: at 8.5 MJ it would be
near the threshold).
Forward test, the only kind that counts: Qatar (race 29 November) and Abu Dhabi (6 December), whose
FIA Power Unit documents are not yet published (Las Vegas's came out two days before its first
practice). No 2026 car has run there, so the tracks come from each circuit's 2025 qualifying
(export_tracks.py --year 2025 into results/tracks_2025): a 2025 car with more downforce, so corner
speeds are higher than a 2026 car's; stated now as a weakness. Solve: original car, 350 kW,
--recharge-mj 8.5, no lift-and-coast, no altitude.
- FL1 (Qatar) and FL2 (Abu Dhabi): the rule's call matches the FIA's published race limit.
The calls are written here after the solves and before either document appears; if a document is
already out when the solve is done, that circuit is dropped. Two binary calls with a base rate of
6 lowered among the 20 races in configs/rules_2026_races.yaml are weak evidence either way, and are reported as a demonstration
of predicting a regulator's choice, not as proof. Not a result: runs not started.

## 2026-11-21 (13:00 IST): FL1 and FL2 calls, before either FIA document

Kaggle, commit 184b07a, tracks from 2025 qualifying (Qatar 5375 m, Abu Dhabi 5225 m), original car,
350 kW, 8.5 MJ; both converged (proven gaps 0.0016 and 0.0053 s).
- Qatar: super-clipping 6.10 MJ per lap (price 0.084 s/MJ). FL1 call: race limit BELOW 8.5 MJ.
- Abu Dhabi: super-clipping 4.91 MJ per lap (price 0.215 s/MJ). FL2 call: race limit BELOW 8.5 MJ.
Searched before writing: neither race document found published.
Found after the rule was fixed and before these calls, and not used to change them: a list of the
FIA's planned QUALIFYING limits published in May (The Race, "F1's new energy rankings for
qualifying revealed") gives Qatar 8 MJ and Abu Dhabi 7 MJ. It is a plan, not the final documents:
it differs from them at Belgium (8 planned, 7 final), Britain (7.5, 6.5), Madrid (8, 7.5) and Austin
(8, 8.5). Among the races in our rules file, every circuit with a final qualifying limit of 8 MJ or
more has a race limit of 8.5 MJ, so if Qatar's plan holds, FL1 is likely to fail. This is recorded
now so that a miss is not explained away later. FL1 and FL2 are judged on the race documents when
they appear.

## 2026-11-21 (afternoon, later still): Limit advisor, predictions before any run

The FIA sets a qualifying recharge limit per circuit (5 to 9 MJ). Its stated aim for the cut from
Miami: "a maximum superclip duration reduced to approximately 2-4 seconds per lap" (FIA statement,
as quoted by SomersF1, April 2026). The regulation's criterion is how much energy braking and
partial throttle can recover. Question: does a circuit-by-circuit limit chosen by the optimum to meet
the FIA's own target agree with the limits the FIA chose, and do the FIA's limits meet the target?
The design follows the darts handicap paper (SSAC 2024 finalist): test the heuristic in use against
its goal, then build an optimization-based alternative.
Run: fia_fix.py --push-lap (qualifying lap: full battery at the start, free at the end, as in
QL1-QL4) at --recharge-mj 5.0, 5.5, ... 9.0 (the regulation's range), original car, 350 kW, the 18
calendar circuits plus Mexico City and Las Vegas, into results/advisor/q_50 ... q_90; judged with
scripts/limit_advisor.py, written before the run. Advised limit: the largest limit on that grid at
which the model super-clips 4.0 s or less (the top of the FIA's range); 5.0 if none.
Checked once on the synthetic demo only (coarse grid, which does not pass the convergence rule;
the full-grid push laps of QL1-QL4 passed it 36 of 36): super-clipping 2.5 s at 6 MJ, 7.6 s at 9 MJ.
- LA1, sanity: super-clipping time does not fall as the limit rises (within 0.2 s, all solves
  converged) at 18 or more of the 20 circuits.
- LA2, the advisor agrees with the FIA: Spearman between the advised limit and the FIA's final
  qualifying limit 0.5 or more, over the 17 circuits raced from Miami on (Australia, China and Japan
  had their limits set under the 250 kW rule and are left out).
- LA3, the FIA's limits meet the FIA's target in the model: at the FIA's own qualifying limit the
  model super-clips 4.0 s or less at 12 or more of the 17. Expected not to hold: the model's speed
  loss in qualifying was 1.94 times the real one (QL2), so it overstates super-clipping; a miss here
  says as much about the model as about the FIA, and is read that way.
Value for practice, stated now: a regulator could run this before an event on a new or changed
circuit (as for Qatar and Abu Dhabi), and the energy price gives the lap-time cost of each choice.
Any miss is reported. Not a result: runs not started.

## 2026-11-21 (afternoon): Limit advisor, LA1-LA3 judged

Kaggle, commit 15f16d7, 180 qualifying-lap solves (20 circuits x 9 limits, 5.0-9.0 MJ); all pass the
convergence rule (largest proven gap 0.004 s). results/advisor/q_50 ... q_90.
- LA1 held, 20 of 20: super-clipping never falls as the limit rises.
- LA2 held: Spearman 0.86 between the advised limit and the FIA's final qualifying limit over the
  17 circuits from Miami on (bar 0.5); 0.80 over all 20, reported, not tested.
- LA3 not held, as expected beforehand: at the FIA's own limit the model super-clips 4.0 s or less
  at 6 of 17 (bar 12).
Advised against the FIA's limit at the 17: lower at 10, equal at 4 (Italy, Hungary, Monaco,
Singapore), higher at 3 (Zandvoort, Miami, Mexico City). The advised limit sits below the FIA's where
the model overstates super-clipping, the direction QL2 (1.94 times) leads one to expect.
Reading: given only the FIA's stated 4 s target and a lap-time-optimal car, the advisor ranks the
circuits almost as the FIA did, which is evidence that the model ranks circuits by how hard
harvesting is, in qualifying, far better than it ranks race speed drops (Y1 0.58). The level is too
strict because of the size error, so the advisor is for ordering and for new circuits, not for the
exact megajoule. The FIA's target and the grid were fixed before the run; nothing was tuned.
Several rankings have now been tested in this project; this one was written with its bar first.

## 2026-11-21 (evening): Instant limit advisor (ML surrogate), predictions before any training run

Each certified solve takes about a minute of GPU time. Networks trained on optimal-control solutions
over many circuits are an established way to get instant answers (Garlick and Bradley 2021, racing
lines). Question: can a small network trained on the 180 certified qualifying-lap solves (LA runs)
predict super-clipping time for a circuit it has never seen, from the circuit's shape and the limit,
with honest uncertainty, well enough to advise limits?
Inputs, from the track file only: lap length, share of the lap with no corner speed limit, longest
such stretch, number of such stretches of 300 m or more, number of corners slower than 150 km/h, and
the recharge limit. Target: super-clipping seconds of the qualifying lap. Models, fixed now: baseline
(median of the other circuits at the same limit), ridge-linear on the six inputs, and an ensemble of
five Gaussian networks (src/erslens/gaussnet.py; 2 layers of 32, 300 epochs, batch 16, learning rate
0.003, seeds 0-4) whose spread is its uncertainty. Test: leave one circuit out, 20 folds, every model
trained only on the other 19. scripts/surrogate.py, written before the run.
The October lesson applies: a network can look accurate and be confidently wrong on what it has not
seen (T1, 3% coverage), so coverage is a prediction, not a footnote.
- ML1: network RMSE at most 0.7 times the baseline's.
- ML2: the network's 90% intervals cover between 80% and 97% of held-out rows.
- ML3: limits advised from the network's held-out predictions (same rule as LA) rank circuits like the
  FIA's at Spearman 0.5 or more over the 17 from Miami on, without running the solver.
- ML4: network RMSE below the linear model's.
Expectation, stated honestly: 20 circuits is little data for a network; ML1 and ML3 I think more
likely than not; ML2 and ML4 I do not know. The run happens after this entry is public.
Any miss is reported. Not a result: training not started.

## 2026-11-21 (evening, later): Instant limit advisor, ML1-ML4 judged

Run here after the predictions were public (commit 39eff79, pushed 15:01 IST), on CPU; a second run
gave identical predictions (largest difference 0.0 s). results/surrogate/loco_predictions.csv.
Leave-one-circuit-out RMSE of super-clipping time: baseline 4.94 s, linear 2.70 s, network 2.15 s.
- ML1 held: network 0.44 times the baseline (bar 0.7).
- ML2 not held: the 90% intervals cover 61.7% of held-out rows (bar 80-97%; mean predicted sd 1.56 s
  against an RMSE of 2.15 s). The ensemble is overconfident on circuits it has not seen, the same
  failure as T1 in October, smaller. Its intervals are not to be used as stated.
- ML3 held: limits advised from the network alone rank circuits like the FIA's at Spearman 0.66 over
  the 17 from Miami on (the solver itself: 0.86, LA2).
- ML4 held: network below linear.
Worst circuits (mean absolute error): Miami 4.0 s, Belgium 3.3, Monaco 2.9, Bahrain 2.7, Las Vegas 2.6.
Time: training five networks on all 20 circuits and advising, 7 s on a laptop-class CPU, against about
a minute of GPU time per solve and 180 solves for the advisor.
Reading: the network gives a usable first answer for a new circuit in seconds, ranks circuits less
well than the solver, and its error bars are too narrow; the certified solver stays the reference.
Fixing the coverage (for example by scaling the intervals on held-out folds) would be a new test
written before it is run, not a change to this one.

## 2026-11-21 (evening): Correction to the source of the 2-4 s target (LA entries)

The LA entry of 2026-11-21 cites the 2-4 s target "as quoted by SomersF1". That post does not
attribute the sentence. Its source is the FIA's own statement on the regulation refinements of
20 April 2026, quoted as the FIA's by PlanetF1, TSN, Racer and Crash.net. The target, the run and
the verdicts are unchanged; only the citation is corrected.

## 2026-11-21 (evening): Honest error bars for the instant advisor (conformal), predictions before any run

ML2 failed: the network ensemble's own 90% intervals covered 62% of held-out circuits. Conformal
prediction rescales an interval by the model's measured errors so that coverage holds without trusting
the model's own spread. Done here strictly: for each held-out circuit, the scale is the conformal 90%
quantile of |error| / predicted sd from an inner leave-one-circuit-out over the other 19 circuits only
(same ensemble, same settings as ML1-ML4), so no circuit informs its own interval.
scripts/conformal.py, written before the run; about 2,000 network fits on CPU.
- CP1: the conformal 90% intervals cover between 80% and 97% of held-out rows.
- CP2: they stay useful: median half-width 5.0 s or less (the network's RMSE is 2.15 s).
Rows within a circuit are not independent, so the finite-sample guarantee is approximate here;
CP1 is the test of whether it holds in practice. Not a result: run not started.

## 2026-11-21 (evening): Race-week pipeline

The out-of-sample procedure (2026-11-14, applied by hand to Mexico City and Las Vegas) now runs itself:
scripts/raceweek.py and a scheduled GitHub workflow, every two hours. After qualifying it builds the
track, solves on CPU, and commits a prediction file before the race; three hours after the race it
measures real laps (multi_race.py --rebase, as for Mexico City) and adds the verdict. A prediction file
is never rewritten; a wet qualifying drops the race; a solve that fails the convergence rule writes
nothing. The race limit must be added by hand from the FIA document, with its source.
Checked before relying on it: a full-grid CPU solve of Mexico City takes 101 s on two cores and gives
0.41 MJ of super-clipping and a 0.856 km/h drop, the values recorded for the published prediction
(0.41 MJ, 0.86 km/h).
Mexico City and Las Vegas are entered in predictions/2026/ from this log. Stated precisely: the Mexico
City prediction was made on 14 November, after its race (1 November) but before its data was opened, as
the protocol says; Las Vegas (21 November) and later races are predicted before the race.

## 2026-11-21 (night): Honest error bars, CP1-CP2 judged

Run here after the predictions were public (commit 35893d8), on CPU, 38 minutes (about 2,000 network
fits). results/surrogate/conformal_predictions.csv.
- CP1 held: the nested conformal 90% intervals cover 91.7% of held-out rows (bar 80-97%; the network's
  own intervals covered 61.7%, ML2).
- CP2 held: median half-width 4.24 s (bar 5.0 s).
The scale factor applied to the network's sd was 2.2-3.4 (mean 2.9): its own spread is about a third of
its real error on an unseen circuit. Coverage is uneven: Belgium and Miami 4 of 9 limits, Las Vegas and
Bahrain 7 of 9, the other 16 circuits 8 or 9 of 9. The guarantee is on average over circuits, not for
each circuit, which is what conformal promises and no more.

## 2026-11-24: The scheduled judgement of Las Vegas failed; cause and fix

Run #5 of the race-week workflow (22 November, about 10:23 UTC, the first run after race end + 3 h)
stopped before judging: "SKIPPED Las Vegas Grand Prix: timing data could not be loaded (no Jolpica race
on 2026-11-21)", then a KeyError in multi_race.py because no race was loaded. Nothing was written and the
prediction file is unchanged.
Cause: openf1.jolpica_laps found Jolpica's round by an exact date match with FastF1's event date. Las
Vegas starts at 20:00 local (04:00 UTC the next day), so two sources can date it a day apart; every
earlier race matched because none crosses midnight UTC. The same exact match was in race_plan.py.
Fix: a round is matched if its date is within one day (races are at least a week apart, so the match
stays unique); multi_race.py now stops with a plain message when no race loads. A test covers a race
dated a day later and a date with no race. The measurement and the verdict rule are unchanged; the
Las Vegas call (clip, 24.1 km/h, 21 November 06:25 UTC) was fixed before the race and is judged with
the same code by hand, then by the workflow for later races.

## 2026-11-24: O1 at Las Vegas judged: held

Judged with the pipeline's own code (scripts/raceweek.py judge), run by hand after the fix above,
commit ec27313. Call made 21 November 06:25 UTC, before the race: clip, model drop 24.1 km/h.
- Real: cars clipped on 90.2% of 194 clean laps (788 candidate laps, 21 drivers), median drop 12.0 km/h.
  The call is "clip" and the share is at least 0.5, so O1 is right at Las Vegas.
- Not carried by a few cars: every one of the 21 drivers clipped on at least 62% of his clean laps.
- Only a quarter of the laps were clean (194 of 788) under the multi_race.py rules; the verdict needs
  only the share, and no driver is below the bar.
- Size: the model's drop is 2.0 times the real median, the same over-statement as in the hindcast
  (1.9-7 times). Out of sample the model again gets the direction right and the size wrong.
Out of sample so far: Mexico City (no clip, real 17.8%) and Las Vegas (clip, real 90.2%), 2 of 2.
O1 needed 2 of the 3 races, so it holds already; Qatar is still predicted and judged by the same rule.

## 2026-11-26: FL1 judged on the Qatar document: held

FIA Doc 3 "Power Unit Information", Qatar Grand Prix, 25 November 2026 16:55 (PDF read from the
fia.com decision documents): race 8.0 MJ without Overtake (8.5 with it), qualifying 6.5 MJ, free
practice 8.5 MJ, out laps 9.0 MJ, power reduction rate 100 kW/s, power-limited distance 3108 m.
- FL1 held: the call was "race limit below 8.5 MJ"; the race limit is 8.0 MJ.
- The May plan's qualifying 8 MJ, recorded on 21 November as a reason FL1 might fail, was not the
  final value: the document sets 6.5 MJ. The worry is withdrawn because the document settles it, not
  because the call held.
- One binary call with a base rate of 7 lowered among the 21 races now in the rules file is weak
  evidence, as the plan said. FL2 (Abu Dhabi) is judged on its document.
Qatar's race and qualifying limits are entered in configs/rules_2026_races.yaml [10], so the
race-week job can predict the Qatar race from its qualifying on 28 November (O1, third race).

## 2026-11-27: Run #20 failed on OpenF1 401; the calendar now falls back to Jolpica

Run #20 (27 November, about 14:00 UTC, during the Qatar weekend) stopped at its first request:
"401 Client Error: Unauthorized" for api.openf1.org/v1/meetings?year=2026. Runs up to #17 on
26 November reached the same endpoint, so the likely cause is OpenF1 refusing free requests while a
session is live; real-time access is paid. Nothing was written and no prediction was due.
Fix: when the session list gets a 401, the job reads the calendar from Jolpica instead (qualifying and
race start times, with qualifying assumed to last 2 h and the race 2.5 h, so it never predicts before
qualifying is over or judges before the race is). Any other error still fails the run. Two tests cover
the fallback and the failure. The predict and judge steps still read OpenF1, after the sessions end.

## 2026-11-30: The automatic Qatar judgement used 2 clean laps; voided, re-measured by rule

The race-week job judged Qatar at 2026-11-30 00:29 UTC: real clip share 0.0, "right": false. That
judgement rests on 2 clean laps of 945 candidates (2 of about 20 drivers); race_summary.csv marks it
used=False. Every race measure in this study excludes a race with fewer than 20 clean laps
(multi_race.py MIN_LAPS); raceweek.judge did not apply that floor. That is a bug in the job, found on
reading the commit, and the 2-lap figure is not a measurement of the race.
Written before the re-measure is run:
- The automatic judgement is moved into the record's "voided" list with this reason (raceweek.py
  void), never deleted; the prediction (clip, 19.88 km/h, 28 November 23:47 UTC) is unchanged.
- judge now refuses to judge below 20 clean laps and tries again on the next run; multi_race.py now
  prints why laps were rejected.
- Qatar is re-measured with the same code. If it yields 20 or more clean laps, that verdict stands,
  whichever way it goes. If it does not, Qatar is reported as not measurable in the open feed and O1
  stays at 2 of 2 judged, with both the 2-lap result and this entry reported in the paper.

## 2026-11-30: Qatar re-measured: 2 clean laps again; not measurable with this detector

The automatic judgement was voided with raceweek.py void (it stays in the record's "voided" list),
and Qatar was re-measured with the same code on the author's machine, 30 November about 06:40 UTC.
Result: 945 candidate laps, 2 clean, used=False. Rejections: no braking deceleration at the end of
the measured straight 543, data ending before braking 232, telemetry gap 109, frozen speed 53, no
flat-out run 6. The data is there (945 race laps); the lap checks reject it at this
circuit, so this is a measurement failure, not missing data. The new floor stopped the judge.
As written before the re-measure, Qatar is reported as not measurable with this detector and is not
judged. O1 (right at 2 or more of the 3 races) held already at Mexico City and Las Vegas and stands
at 2 of 2 judged. The prediction (clip, 19.88 km/h, made before the race) stays in the record.
Not done, on purpose: adjusting the lap checks for Qatar now, after its call is known, would be
fitting the measure to the result. The checks are examined for Qatar only as future work, and any
change is tested first on the 16 hindcast races and Mexico City and Las Vegas.

## 2026-11-30 (later): Why Qatar failed: a split straight at the reference lap's line; fixed

Cause, found with scripts/diagnose_straight.py (read-only) on Qatar, Las Vegas and Mexico City:
the qualifying reference lap at Qatar ends with 15 m off full throttle at the line, which splits
Lusail's main straight (5000-5370 m and 0-610 m) in two. The longest unsplit flat-out run was then a
905 m stretch through the fast corners before the main straight (3195-4100 m), taken flat on the
qualifying lap but not in the race: in race laps the flat-out run there ends a median 444 m before
the reference end, and no hard braking follows (543 laps rejected for no braking deceleration, 232
for data ending before braking). The model side has the same split (its free run 1020-1925 m in
the solver's frame, 905 m), so the Qatar call was made on that stretch too. Las Vegas (10 m gap,
window unchanged) and Mexico City (no gap) are unaffected.
Fix: derate_analysis.bridge_seam makes a non-flat stretch of at most 30 m that touches the
reference lap's ends flat when there are flat samples on both sides of the line. Of the 21 stored
tracks, it changes the measured straight at two: Qatar (main straight measured whole, about 1 km)
and Hungary (3540-4225 m instead of 3770-4225 m); Belgium (70 m) and Britain (60 m) have longer
non-flat stretches at the line and are left alone, as real corners. Tests: tests/test_seam_bridge.py.
Use: the race-week job bridges the track before solving and measures with multi_race.py
--seam-bridge, so prediction and measurement use the same straight from the next race on. Without
the flag multi_race.py reproduces the published hindcast exactly; the hindcast is not re-run today,
because the FastF1 archive it came from is no longer served and its numbers are what the paper
reports. Hungary's hindcast row is therefore measured on 455 m of its main straight, on both sides.
Qatar: closed, not judged (raceweek.py close). Its call was made on the wrong stretch, so no later
run may judge it with the fixed method. scripts/seam_fix_check.py measures Qatar and Hungary with the
bridge on both sides, written to results/seam_fix only, as an observation that counts for nothing.

## 2026-11-30 (later): Seam-fix observation for Qatar and Hungary (counts for nothing)

scripts/seam_fix_check.py, run on the author's machine after commit 8044ef4, written to
results/seam_fix. Both sides with the line bridged (Qatar 15 m, Hungary 20 m), model re-solved on the
CPU (original car, 350 kW, race limit), real laps from OpenF1.
- Hungary: the whole main straight (685 m, against 455 m in the hindcast). Real: 71 clean laps,
  clip share 0.028 (hindcast 0.014), median drop 0.0 km/h. Model: 8.05 km/h (hindcast 6.53). The
  verdicts are the ones the hindcast has: real cars barely clip, the model clips. No published
  number or verdict changes; Hungary stays one of the three Y2 mismatches.
- Qatar: the main straight measured whole (1000 m). Real: 651 clean laps from 22 drivers (270
  rejected for telemetry gaps), clip share 0.81, median drop 7.0 km/h. Model on the same straight:
  21.41 km/h, a clip call, about three times the real size.
Qatar stays closed and is not added to O1: the model was re-solved after the race with a track
changed after the call was known. It is reported as an observation only. It is in line with the
other races: direction right, size too large.

## 2026-12-02: Calibrated race forecasts (probability of clipping, corrected size), predictions before any fit

Why: the race call is a hard rule (model drop >= 3 km/h means clip) and the model's drop is known to
be too large (Las Vegas model 24.1, real median 12.0; Qatar observation about three times). A
forecast that others can act on needs a probability and a size with a stated range, scored with
proper rules. Nothing of this kind is in the repository (searched: no Brier score, no logistic
model, no interval on the race drop; the conformal entry of 2026-11-21 is for the lap-time advisor).
Data: the 16 hindcast races of Y1-Y2 (hindcast_2026.table on fia_fix_calendar_c and
multi_rebased_mid/R/race_summary.csv), exactly as published. These races have been seen before, so
these marks test the method, not the world; the test that counts is the 2027 season (below).
Methods, all leave-one-race-out (each race forecast from a fit on the other 15):
- Probability: logistic regression of clipped (clip_share >= 0.5) on model drop in km/h,
  L2-penalised, scikit-learn default C = 1.0 (my pick; it keeps the fit finite if the classes
  nearly separate).
- Size: observed median drop = a + b * model drop, ordinary least squares (my pick, the simplest).
- Range: jackknife+ 80% interval (Barber, Candes, Ramdas and Tibshirani 2021, Ann. Statist.),
  computed for each held-out race from the other 15 alone.
Pass marks:
- PF1: Brier score of the probabilities below that of the base rate (share of clipped races among
  the other 15).
- PF2: Brier score below 0.1875, the hard rule's (3 of 16 wrong, scored as 0 or 1).
- PS1: mean absolute error of the corrected size below that of the raw model drop.
- PS2: at least 11 of 16 observed medians inside their 80% interval (at a true 80%, this happens
  with probability 0.92; 12 or more only 0.80).
Check that is reported but decides nothing (2 races): fitted on all 16, Mexico City and Las Vegas
each get a probability on the side of 0.5 that matches what happened and a real median inside the
80% interval. Qatar is not used (closed, not judged).
If PF1 or PS1 misses, the hard rule and raw size stay as the published forecast. Whatever happens,
the 2027 pass marks for the season (Brier score and interval coverage over every judged race) are
registered in a separate entry before the first 2027 race, from the method as it stands then.

## 2026-12-02: Calibrated race forecasts, PF1-PF2 and PS1-PS2 judged: all held

Run once, as registered, with scikit-learn in an analysis notebook, then reproduced by
src/erslens/calibrate.py (numpy only; probabilities within 1e-5 of scikit-learn's, intervals
identical) and scripts/calibrate_forecast.py, written to results/calibrated.
- PF1 held: Brier score 0.144 against 0.244 for the base rate.
- PF2 held: 0.144 against 0.1875 for the hard rule. The gain comes from saying "unsure" near the
  threshold (United States 0.42, Spain 0.40, both clipped) instead of a flat call.
- PS1 held: mean absolute error 7.7 km/h corrected against 12.0 raw. Fit on all 16:
  real median drop = 2.5 + 0.38 x model drop.
- PS2 held: 13 of 16 inside the 80% range.
Misses that must be reported with these: Barcelona gets probability 1.00 and did not clip (clip
share 0.39), the one confident miss; Japan's real drop (46 km/h) is far above its range; the range
is wide, 22 km/h on average, so the size forecast is honest rather than sharp. Sixteen races, seen
before: this shows the method is sound, not that it will hold in 2027.
Check that decides nothing: Mexico City P(clip) 0.14, range 0-13.0 km/h, real 1.0 (no clip):
right side, inside. Las Vegas P(clip) 0.91, range 1.5-23.9, real 12.0 (clip): right side, inside.
From now on, each race-week prediction also records the probability and the 80% range under
"calibrated" (fitted on results/calibrated/hindcast.csv), and the judgement records whether the
real median was inside it ("inside_80"). The call that O1 judges stays the hard rule, as registered.
Abu Dhabi will be the first race forecast this way; one race decides nothing about calibration.
Figure: docs/calibrated_forecast.png.

## 2026-12-02 (later): Race-week pipeline made season-aware for 2027 (engineering, no test)

scripts/raceweek.py now takes the car file, rules file, super-clip limit and protocol from a table of
seasons (SEASONS). 2026 is unchanged: configs/car_2026.yaml, configs/rules_2026_races.yaml, 350 kW,
the protocol of 2026-11-14 and 2026-11-21. 2027 is in the table with configs/car_2027.yaml and a new,
empty configs/rules_2027_races.yaml, and with no protocol: until a 2027 protocol is registered in
this log and entered in SEASONS, the job stops before predicting any 2027 race. For 2027 each race's
super-clip limit must be entered from its FIA document (superclip_max_w), as the recharge limit
already is; the job stops and says so if it is missing. The 2027 power unit rules (MGU-K deployment
300 kW, harvesting 375 kW, internal combustion about 20 kW more) were ratified by the WMSC on
23 June 2026 and are already in configs/car_2027.yaml. scripts/fia_fix.py gains --car-config and
--rules. The job's default year is now the current UTC year (2026 until 31 December).
Check, on the author's machine: Las Vegas solved through the new options with the 2026 files must
give the published prediction, 24.11 km/h.

## 2026-12-02 (later): The 2027 season protocol, registered before any 2027 session

Registered now, before Abu Dhabi 2026 is run and before any 2027 session, so that no 2027 result and
no later 2026 result can shape it. Changes after today are new dated entries and are reported as such.

What is forecast, at every 2027 race, by the race-week job, after qualifying and before the race:
- Track from that event's qualifying only, seam bridged (log 2026-11-30), original car of
  configs/car_2027.yaml as it stands today (ratified 2027 rules: deployment 300 kW, harvesting
  375 kW, internal combustion about +20 kW; speed taper as in that file for every race), no
  lift-and-coast, no altitude.
- Limits from the event's FIA "Power Unit Information" document, entered with their source in
  configs/rules_2027_races.yaml: the race recharge limit without Overtake, and the super-clip power
  limit. Nothing else from the document is used. If the document gives no super-clip limit, the
  race is not predicted and is reported as such.
- The call: clip if the model drop is 3 km/h or more (unchanged).
- The probability of clipping and the corrected size with its 80% range, refitted before each race
  on every race measured so far (prequential, Dawid 1984): the 16 hindcast races, then every live
  race judged before this prediction is made (2026 Mexico City and Las Vegas, Abu Dhabi if judged,
  and the 2027 races in order). Closed or voided races are not used. Same methods as 2026-12-02
  (penalised logistic, C = 1; least-squares line; jackknife+ at 80%).
- Recorded beside it, deciding nothing: the frozen fit (16 hindcast races only), and an adaptive
  80% range (adaptive conformal inference, Gibbs and Candes 2021, NeurIPS): the level used for race
  t is alpha_t, starting at 0.2 and updated after each judged 2027 race by
  alpha <- alpha + 0.05 * (0.2 - miss), miss 1 if the real median fell outside that race's adaptive
  range, else 0 (step 0.05, my pick for a season of about 24 races); an alpha too small for the
  number of races gives an unbounded range, counted as covering.
Why refit: the 2027 car is different, so the mapping from model drop to real drop may move; a fit
that learns from each judged race is the standard answer, and every forecast is still made before
its race.
Judged, as in 2026: real race laps from OpenF1, seam bridged, at least 20 clean laps; clipped if half
or more of clean laps clip. Not judged, and reported: wet qualifying, fewer than 20 clean laps,
cancelled races, races with no super-clip limit in the document.

Pass marks for the season, judged once after the last 2027 race on every judged 2027 race (N):
- S1: Brier score of the probabilities below that of the running base rate (share clipped among the
  races the fit used at the time).
- S2: Brier score below that of the hard rule (0 or 1) on the same races.
- S3: the hard-rule call right more often than the running majority call (the more common outcome
  among the races the fit used at the time).
- S4: mean absolute error of the corrected size below that of the raw model drop.
- S5: number of real medians inside their 80% range, k, not too low: held unless the chance of k
  or fewer at a true 80% (binomial, N races) is under 0.05.
If N is below 10, nothing is declared held or not held; the numbers are reported as they are.
Code that implements this is committed today (scripts/raceweek.py SEASONS[2027],
src/erslens/calibrate.py, scripts/season_score.py), and tagged protocol-2027-v1 by the author.

## 2026-12-02 (later): Real clipping by power unit maker, exploratory, method fixed before teams are joined

Question: in 2026 races, do cars with one maker's power unit clip on the longest straight more or
less than the rest, beyond what their team alone explains? No prediction is made: this is
exploratory, and is reported whatever it shows. It is fixed here before any driver is matched to a
team, so the choice of method cannot follow the answer. Searched first: nothing in this repository
splits real clipping by team or maker, and no public source found does this from timing data.
Data: the per-lap tables of the 16 races used in Y1-Y2 (results/multi_rebased_mid/R, used = True),
as published; a lap clips if its full-throttle drop is 3 km/h or more. Each driver is matched to the
team he raced for at that event from Jolpica's race results (scripts/team_map.py), and each team to
its maker from configs/power_units_2026.yaml (Mercedes: Mercedes, McLaren, Williams, Alpine;
Ferrari: Ferrari, Haas, Cadillac; Red Bull Ford: Red Bull, Racing Bulls; Honda: Aston Martin; Audi:
Audi; source in the file). Unmatched drivers are reported and left out.
Method (scripts/pu_clipping.py):
- Team excess in a race: the team's share of clean laps that clip, minus the share for all clean
  laps of that race, for teams with at least 5 clean laps there (my pick). This removes the circuit.
- Team excess for the season: the mean of its race excesses; 95% interval by resampling races
  (2,000 draws, seed 0).
- Maker excess: the mean of its teams' season excesses, each team weighted equally.
- Does the maker matter beyond the team? Statistic: the spread of team excesses between makers
  (sum over makers of teams x (maker mean - mean of all teams) squared). Its p-value: the share of
  every relabelling of the 11 teams into groups of the same sizes (4, 3, 2, 1, 1) whose statistic is
  at least the observed one (all 69,300 relabellings, exact).
Reading, written now: a small p-value means teams sharing a maker are more alike than chance
groupings of teams; it does not show the power unit is the cause, because clipping also follows
each team's energy strategy and drag, and three makers have one or two teams. The descriptive
excesses are reported either way.

## 2026-12-02 (later): Real clipping by power unit maker, results

Run once on the author's machine (team_map.py, then pu_clipping.py, commit e5f9ddd) and reproduced
here byte for byte. 16 races, 8,018 clean laps, every driver matched (352 driver-races, 11 teams;
Lawson is with Racing Bulls at some races and Red Bull at others, matched race by race).
Does the maker matter beyond the team? Not shown: spread 0.0261, p = 0.195 over all 69,300
regroupings. Teams sharing a maker are not more alike than chance groupings.
Team excess over the field's clip share at the same race (percentage points, 95% race-resampled):
Ferrari +9.7 (+3.9 to +17.1), Haas +6.1 (+1.7 to +12.4), Cadillac +5.2 (-1.1 to +13.2),
McLaren +3.2, Mercedes +1.4, Aston Martin +1.1, Red Bull -0.8, Audi -2.3, Williams -2.7,
Alpine -9.8 (-17.7 to -3.1), Racing Bulls -12.9 (-21.6 to -5.2).
Maker means (teams weighted equally): Ferrari +7.0, Honda +1.1, Mercedes -2.0, Audi -2.3,
Red Bull Ford -6.8.
Reading: the teams differ more than their makers do. Within Mercedes the four teams run from +3.2 to
-9.8, and within Red Bull Ford from -0.8 to -12.9, which points to each team's energy strategy or
drag rather than the power unit. One pattern was seen only after looking: all three Ferrari-powered
teams clip more than the field. Found this way, it is a question, not a finding; it is registered
below as a hypothesis for races not yet run. Figure: docs/pu_clipping.png.

## 2026-12-02 (later): Hypothesis HF, registered before Abu Dhabi 2026 and before any 2027 session

HF: in races not yet run, teams with Ferrari power units clip more than the field.
Test: every judged 2027 race-week race (judged as in the 2027 protocol), drivers matched to teams by
scripts/team_map.py --raceweek --year 2027 and to makers by configs/power_units_2027.yaml (to be
confirmed against the published 2027 supply, with its source, before the first 2027 race), measured
by scripts/pu_clipping.py --raceweek --year 2027 with the same method as above. Statistic: the mean
season excess of the Ferrari-powered teams, each team weighted equally; 95% interval from resampling
races (2,000 draws, seed 0).
Pass mark: HF held if the interval's lower end is above zero; not held otherwise. Fewer than 10
judged races: no verdict. Judged once, after the last 2027 race.
Abu Dhabi 2026, if judged, is run the same way (--raceweek --year 2026) and reported; one race
decides nothing.

## 2026-12-02 (later): Do the verdicts hinge on our two cut-offs? Predictions before the run

The call and the verdict rest on two numbers we chose: 3 km/h (a model drop of that much is a "clip"
call, and a real lap with a full-throttle drop of that much clips) and one half (a race clipped if
half or more of its clean laps clip). Re-judge with each pair from a grid, all else as published.
Grid (my pick, around the published values): threshold 2, 3, 4, 5 km/h, used for both the call and
the lap; race cut 0.3, 0.4, 0.5, 0.6, 0.7 of clean laps; 20 pairs.
Data: the 16 races of Y1-Y2 (model drop from the hindcast table, per-lap tables of
results/multi_rebased_mid/R), Mexico City (results/oos_real/R) and Las Vegas
(results/raceweek/2026/las-vegas/real/R), as published. Qatar is closed and not used.
Pass marks:
- R1: on the 16 races, the call is right more often than the majority call (always the more common
  outcome at that pair) in at least 16 of the 20 pairs.
- R2: the Mexico City and Las Vegas verdicts (both right) are unchanged in all 20 pairs.
Reported beside them: the number right of 16 at every pair, and how many races change verdict.

## 2026-12-02 (later): Cut-offs, R1 and R2 judged: both held

scripts/robustness.py, results/robustness. At the published pair (3 km/h, one half) it reproduces
Y2 exactly (13 of 16) and both live verdicts.
- R1 held: the call beats the majority call in 20 of 20 pairs. Right of 16, threshold by race cut
  0.3 / 0.4 / 0.5 / 0.6 / 0.7: 2 km/h 15 15 14 13 13; 3 km/h 15 13 13 13 12; 4 km/h 14 13 13 12 11;
  5 km/h 14 13 12 12 10. The majority call gets 8 to 13 right.
- R2 held: Mexico City and Las Vegas are right in all 40 cases (Mexico's clip share 0.30 at most,
  Las Vegas's at least 0.90 at 2 km/h and 3 km/h).
At most 3 of the 16 verdicts change at any pair. The published pair is not the best-scoring one
(2 km/h with 0.3 gets 15); it stays, since choosing a pair after seeing this grid would fit the
cut-offs to the answer.

## 2026-12-02 (later): Audit from start to finish; inputs re-checked at their sources

Done because a fix found later costs more than a check now. Nothing below changes a registered
result; every finding is recorded, including one that bears on a published miss.
- Race recharge limits: re-read straight from the FIA Power Unit Information documents on fia.com
  for 17 events today (Australia, China, Japan, Miami, Canada, Monaco, Barcelona, Austria, Britain,
  Belgium, Hungary, Italy, Spain, Azerbaijan, Singapore, United States, Mexico City); race and
  qualifying limits all match configs/rules_2026_races.yaml. Mexico City, until now sourced from a
  secondary copy, is confirmed from the FIA document (29 October 2026: race 8.5 MJ, qualifying
  8.5 MJ). Las Vegas and Qatar were read on their weekends. The Dutch and Bahrain (Sepang) documents
  could not be fetched today; their values stay from the 2026-11-03 reading.
- Car rules: 2026 Section C Issue 21 (19 October 2026): ERS-K 350 kW (C5.2.7), the speed taper
  1800 - 5v below 340 km/h, 6900 - 20v to 345, zero above (C5.2.8 i), state-of-charge window 4 MJ
  (C5.2.9), all as in configs/car_2026.yaml, whose comments called the 4 MJ an estimate and the taper
  unchecked since 2024; the comments are corrected, no value changes. 2027 Section C Issue 3
  (1 October 2026): ERS-K 375 kW, 300 kW without Overtake and in qualifying, the same taper, 4.5 MJ
  window, fuel energy flow 3150 MJ/h: all as in configs/car_2027.yaml.
- Bahrain (held at Sepang, 4 October 2026) was the first wet race of 2026: heavy rain delayed the
  start and the race ran from wet to dry; qualifying was dry, so the race was judged as registered.
  It is one of the three Y2 misses (model 6.95 km/h, real clip share 0.40). Its clean laps rise in
  clip share as the race went on (laps 11-20: 0.26, 21-30: 0.36, 31-40: 0.47, 41-50: 0.70; only 18
  clean laps before lap 11), consistent with a drying track changing how cars used energy. Y2 stays
  13 of 16 as registered; this is a disclosure, not a correction. From Abu Dhabi on, a race run
  partly wet is still judged as registered and is noted as such in the report.
- Numbers: scripts/paper_numbers.py reproduces Y1 (0.58), Y2 (13 of 16), C1, LC2 and the 2027
  forecast counts as published.

## 2026-12-02 (later): Open dataset (no test)

results/dataset, built by scripts/export_dataset.py from files already in the repository, nothing
recomputed: races.csv (16 races: clip share, median drop, model drop and call, FIA race and
qualifying limits, wet flag), laps.csv (8,018 clean laps with team and maker), teams.csv,
forecasts.csv, and a data card (docs/dataset_card.md). Checked by a test against the published
numbers: 13 of 16 calls right, clip shares equal to race_summary.csv. Data under CC BY 4.0; for
Kaggle (results/dataset/dataset-metadata.json) and the Zenodo record.

## 2026-12-02 (later): Do cars that are faster in a straight line clip more? Predictions before any data

Why: the model uses one car for the whole field, and the team analysis (above) found teams differ
in how often they clip, by more than their power unit makers do. The regulations give a physical
reason to expect straight-line speed to matter: the MGU-K may deploy at most 1800 - 5v kW
(C5.2.8 i), which falls below its 350 kW limit from 290 km/h and to zero at 345 km/h, so a car that
reaches high speed sooner (less drag, more engine power) runs into the taper sooner and should lose
speed at full throttle more often. Searched first: no straight-line speed measure has been used in
this repository, and OpenF1's speed-trap field (st_speed) has never been read.
Predictor, chosen so it cannot share noise with the outcome: each driver's highest speed-trap
reading in that event's qualifying session (OpenF1 laps, st_speed), never the race. A team's speed
in a race: the median over its drivers; centred on the field (minus the median over all drivers
with a reading). Outcome: the team clip-share excess already published (results/pu_clipping), and
its per-race values. 16 races of Y1-Y2, teams matched as there. Data: scripts/speed_traps.py
(author's machine, network), analysis scripts/speed_vs_clipping.py.
Pass marks (prediction: positive):
- SP1 (teams): Spearman correlation between the 11 teams' season speed excess and season clip
  excess above zero, one-sided permutation p below 0.05 (100,000 random relabellings, seed 0).
- SP2 (team-races): Spearman correlation over every (race, team) pair between centred speed and
  clip excess above zero, with the 95% interval from resampling races (2,000 draws, seed 0) above
  zero.
Reported, deciding nothing: the same with each driver's median race speed-trap reading in place of
qualifying (shares the race session, so it is a check, not a test); each team's clip excess left
after a straight-line fit on speed, and the mean of that remainder for the Ferrari-powered teams
(HF is still judged only on 2027). Qualifying sessions with fewer than 10 drivers with a reading
are left out and reported.
Reading, written now: a held SP1 and SP2 say teams that are faster through the speed trap clip
more, as the taper predicts; it does not separate drag from engine power, and qualifying runs at a
different energy limit from the race.

## 2026-12-02 (later): Straight-line speed and clipping, SP1 and SP2 judged: neither held

Data fetched and the analysis run once on the author's machine after the predictions were pushed
(commits da621fb, then 5b154ca); reproduced here, pairs.csv and teams.csv byte for byte
(summary.json now rounded to 6 decimals, its only difference having been the 16th digit).
Every qualifying session had at least 21 drivers with a reading; no race left out.
- SP1 not held: Spearman -0.41 across the 11 teams, one-sided p = 0.90. The sign is the opposite
  of the prediction: Alpine, fastest through the qualifying trap (+4.7 km/h over the field), clips
  9.8 points less than the field; Aston Martin, slowest (-8.7 km/h), clips about as the field.
- SP2 not held: Spearman -0.06 over 171 race-team pairs, 95% interval -0.19 to +0.09.
- Race speed-trap check (decides nothing): -0.21 across teams, -0.06 over pairs.
- After a straight-line fit on speed, the Ferrari-powered teams still clip 7.0 points more than
  the fit gives.
Reading: the regulations' taper gives a reason for faster cars to clip more, and the data do not
show it, at the level of teams or of team-races. Straight-line speed does not explain why teams
differ in how often they clip, which leaves each team's energy management (when it harvests and
deploys) as the explanation the data have not ruled out; this test does not show that directly.
For forecasting, a team-specific forecast built from car speed is not supported; a team's own
clipping record is the candidate, to be registered before it is used. Figure:
docs/speed_vs_clipping.png.

## 2026-12-03: FL2 judged on the Abu Dhabi document: not held; Abu Dhabi limits entered

FIA Doc 5 "Power Unit Information", Abu Dhabi Grand Prix (Round R23, Yas Island, centreline
5.281 km), 3 December 2026 10:25 (PDF read from the fia.com decision documents): race 8.5 MJ
without Overtake (9.0 with it), qualifying 6.5 MJ, free practice 9.0 MJ, out laps 9.0 MJ, power
reduction rate 100 kW/s, power-limited distance 3065 m. Values read in the order the document prints
them, the same order as Qatar's, and checked twice.
- FL2 not held: the call (2026-11-21) was "race limit below 8.5 MJ"; the race limit is 8.5 MJ.
- The rule (super-clipping of 4.0 MJ or more at 8.5 MJ means a lowered race limit) now fails at
  Abu Dhabi (4.91 MJ) the same way it failed at Belgium, Barcelona and Japan (4.9-5.5 MJ, all
  8.5 MJ): between about 4 and 5.5 MJ the FIA has kept 8.5 MJ four times and lowered once (Las
  Vegas). The forward record is 1 of 2 (FL1 held, FL2 not held); two calls are weak evidence either
  way, as registered.
- The May plan's qualifying figure for Abu Dhabi (7 MJ) was not the final value either: 6.5 MJ.
The race and qualifying limits are entered in configs/rules_2026_races.yaml [11]. The race-week
job will now predict the Abu Dhabi race from its qualifying on 5 December (O1, fourth race; the first
predicted with the seam bridge and with the calibrated probability and range, both as registered).

## 2026-12-03: Does a team's clipping carry over from race to race? Predictions before the run

Why: a team-specific forecast for 2027 is only worth building if a team's tendency to clip more or
less than the field persists; car speed does not explain it (SP1, SP2). Searched first: nothing in
this repository looks at the order of races. The season means per team are published (team
analysis, 2026-12-02); how they move from race to race has not been looked at.
Data: results/pu_clipping/race_team_excess.csv (each team's clip-share excess over the field at
each of the 16 races), in race date order (race_summary.csv).
Forecaster, fixed now: before race k, each team's forecast excess is the sum of its excesses at
races 1..k-1 divided by (the number of those races + 3), the mean of its past shrunk towards zero
as if it had 3 more races at the field's share (3 is my pick, before any run). Baseline: zero, the
field. Races 4 to 16 are forecast (13 races), so every forecast has at least 3 races behind it.
Pass marks:
- TP1: mean squared error of the forecast over every forecast team-race below the baseline's.
- TP2: Spearman correlation between forecast and actual team excess, one per race, averaged over
  the 13 races, above zero, with the 95% interval from resampling those races (2,000 draws, seed 0)
  above zero.
Reported, deciding nothing: the same without shrinking (plain past mean), and the mean squared
error race by race. Reading, written now: TP1 and TP2 held would mean a team's clipping is a habit
that can be forecast from its past, and a team-specific forecast is worth registering for 2027;
not held would mean the team differences, though real over a season, do not help predict the next
race. Code: scripts/team_persistence.py.

## 2026-12-03: Team persistence, TP1 held, TP2 not held as registered

Run once on the author's machine after the predictions were pushed (commit 4041c01); reproduced
here to the printed digits. 13 races (4 to 16), 140 team-race forecasts.
- TP1 held: mean squared error 0.02166 against 0.02299 for the field, 6% lower. The gain is at the
  races where teams differ most (Austria, Netherlands, Italy, Bahrain); at races where almost no one
  clipped (Hungary, Azerbaijan, Singapore, United States) the forecast does worse than the field.
- TP2 not held as registered: at Singapore no team clipped on any clean lap, every team's excess is
  0, and the rank correlation for that race is undefined; the registered average then has no
  interval. The plan did not say what to do with such a race, an oversight in the plan. Leaving out
  races whose correlation is undefined, a rule decided after the run and reported only beside the
  verdict: mean 0.264 over 12 races, 95% 0.096 to 0.430, positive at 10 of 12. The verdict stays
  "not held as registered".
- Unshrunk check (decides nothing): mean squared error 0.02285 (0.6% below the field), mean
  Spearman 0.269: shrinking towards the field is what makes the forecast better than the field.
Reading: a team's tendency to clip more or less than the field carries over from race to race, but
weakly: it orders the teams somewhat better than chance and cuts the error by 6%. A team-specific
forecast for 2027 is worth registering only as a reported addition, with races where no one clips
handled in the plan from the start. scripts/team_persistence.py now reports the registered verdict
and, labelled, the variant with such races left out.

## 2026-12-03: Correction, the data licence is CC BY-NC-SA 4.0, not CC BY 4.0

The dataset card, the README and the Kaggle metadata said the data was CC BY 4.0. That was wrong.
OpenF1 publishes its data under CC BY-NC-SA 4.0 (footer of openf1.org, read 3 December 2026), and
Jolpica's terms say "The data is licensed under Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International (CC BY-NC-SA 4.0)" (TERMS.md in jolpica/jolpica-f1, read the same day). Share-alike
means data derived from them must carry the same licence, and non-commercial means it may not be
sold or used commercially. The data (results/, predictions/, the site's data files and the Kaggle
dataset) is now CC BY-NC-SA 4.0; the code stays MIT. The Kaggle dataset was still private when this
was found, so it was never published under the wrong licence there. Earlier entries are left as
written; this entry supersedes the licence they state.

## 2026-12-03: Correction, the 2027 rules do not contain the 2026 speed taper

The audit entry of 2026-12-02 said that 2027 Section C Issue 3 (1 October 2026) keeps "the same
taper", and the comment in configs/car_2027.yaml said so. That was wrong. It came from reading the
PDF's extracted text, which drops the FIA's revision markup. Read on the rendered pages of Section C
Issue 04 (19 October 2026, pages C71-C72), with the document's own convention (purple: changes
relative to 2026, approved earlier; pink: changes relative to Issue 03):
- C5.2.8: the 2026 speed formulas, "When Overtake is not active" (1800 - 5v below 340 km/h,
  6900 - 20v to 345 km/h, zero above) and "When Overtake is active" (7100 - 20v below 355 km/h),
  are struck through in purple, so they were already removed before Issue 04.
- In their place: 350 kW when Overtake is active in the race, 300 kW in qualifying and when
  Overtake is not active in the race, and 250 kW in power-limited periods on specified circuit
  sectors. "Further limits apply ... in the form of curves dependent on car speed for Normal and
  Low Grip conditions, the details of which may be found in FIA-F1-DOC-111", which is not public.
- The sector clause (iii) appears twice on these pages: once with its speed formula struck through
  in pink, once in black. Which one stands cannot be told from the document; nothing here uses it.
- Unchanged by this: C5.2.7 375 kW, C5.2.9 4.5 MJ, C5.2.10 8.5 MJ reducible to 7 MJ.
The entry of 2026-11-13 was right: the 2027 curves are in FIA-F1-DOC-111 and unknown, which is why
scripts/forecast_2027.py solves each circuit for a family of curves and the README says the same.
No value, prediction or result changes. configs/car_2027.yaml keeps the 2026 curve as one member of
that family, now labelled an assumption. The 2027 race-week calls use that file, so each 2027 call
rests on this assumption; the protocol already judges them against measured clipping, not against
the curve.

## 2026-12-07: Abu Dhabi 2026 judged, the first race forecast with a probability and a range

Made by the race-week job after qualifying (2026-12-05 21:57 UTC, code 600e10f) and judged after the
race (2026-12-06 21:58 UTC), as registered (log 2026-11-14 and 2026-11-21; calibrated forecast
recorded as in log 2026-12-02):
- Call: clip (model drop 25.11 km/h). Real: clip share 0.875 on 690 clean laps of 961 candidates,
  21 drivers, median full-throttle drop 7.0 km/h. Right.
- Calibrated: P(clip) 0.923, size 12.0 km/h, 80% range 2.0-24.4 km/h. The real 7.0 km/h is inside.
- Forward record of race-week calls: 3 judged, 3 right (Mexico City, Las Vegas, Abu Dhabi); Qatar
  closed and not judged (log 2026-11-30). Three races decide nothing about calibration; the season
  score S1-S5 needs 10 judged races and is not run.

## 2026-12-07: 2026 power-unit articles re-checked on the rendered pages of the current rules

Every 2026 value the model uses was read again on the rendered pages (C64-C65) of 2026 Section C
Issue 21 (19 October 2026), the newest issue on fia.com on this date, not on extracted text (lesson
of log 2026-12-03). That issue marks changes from Issue 20 in pink; everything below is black,
so in force and unchanged:
- C5.2.7: 350 kW. C5.2.8 i (Overtake not active): 1800 - 5v kW below 340 km/h, 6900 - 20v kW from
  340 to 345 km/h, zero above, as in configs/car_2026.yaml. C5.2.9: 4 MJ. C5.2.10: 8.5 MJ per lap,
  reducible to 7 MJ, plus up to 0.5 MJ under B7.2.
- Issue 21 changes, in pink: C5.2.8 iii and iv now apply "during any power limited period"; the
  qualifying floor of C5.2.10 a ii falls from 5 MJ to 4 MJ. Neither changes a value we use: our
  lowest qualifying limit is 5 MJ (Italian Grand Prix), within both floors.
Nothing changes in the model, the results or the paper.

## 2026-12-07: Fix, pu_clipping.py --raceweek could not find Mexico City's laps (engineering)

Run on the author's machine for the Abu Dhabi report that HF promises (log 2026-12-02), the script
stopped: it looked for every judged race's laps under results/raceweek/, but Mexico City was judged by
hand before the job existed and its laps are in results/oos_real/R (log 2026-11-14), as
scripts/robustness.py already knew. scripts/raceweek.py now gives each judged race's per-lap file
(per_lap_file), with that one exception listed, and pu_clipping.py uses it. New test: every judged
2026 race has its per-lap file, with at least as many laps as were judged. No result was produced
before the fix, so nothing changes.

## 2026-12-07: HF run on the judged 2026 race-week races, as promised; no verdict

As registered (log 2026-12-02, HF): scripts/team_map.py --raceweek --year 2026, then
scripts/pu_clipping.py --raceweek --year 2026, run on the author's machine after the fix above.
Races: Mexico City, Las Vegas and Abu Dhabi (Qatar closed). 66 driver-races matched to 11 teams.
- HF statistic: Ferrari-powered teams (Ferrari, Haas, Cadillac) +0.040 above the field, 95% interval
  +0.006 to +0.073. Verdict: none, as registered: 3 races, fewer than the 10 that HF needs, and HF is
  judged only on the 2027 races. One reason not to read the interval as evidence: resampling 3 races
  can give only 10 different sets of races, so the interval is coarse.
- Teams (mean race excess): McLaren +0.160 the highest, Audi -0.091 the lowest. Aston Martin had five
  or more clean laps in only 1 of the 3 races, so its interval is that one race (and numpy warns
  "Mean of empty slice" for the resamples that leave that race out; those are skipped, and the HF
  statistic, which does not include Aston Martin, is unaffected).
- Makers (mean of their teams): Audi -0.091, Red Bull Ford -0.010, Mercedes +0.012, Ferrari +0.040,
  Honda +0.066 (one team, one race).
Files: results/pu_clipping/raceweek_2026/ (teams.csv, race_team_excess.csv, team_excess.csv,
maker_excess.csv, summary.json).

## 2026-12-07: Kaggle licence name corrected (engineering)

The full name written on 2026-12-03, "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA
4.0)", was rejected by Kaggle ("You've specified an invalid license"), so the dataset kept CC BY 4.0.
It was private throughout and was never shown under either licence. The licence was then set to
CC BY-NC-SA 4.0 on the dataset page, and Kaggle's metadata read back gives "CC-BY-NC-SA-4.0" (one of
the names listed in Kaggle's datasets_metadata.md). scripts/export_dataset.py now writes that name,
and the test checks it exactly. The data licence itself is unchanged: CC BY-NC-SA 4.0.

## 2026-12-07: Open dataset published on Kaggle

zenithbyte/f1-2026-battery-clipping was made public on 2026-12-07, after its licence was set to
CC BY-NC-SA 4.0 (entries above) and after the Abu Dhabi forecast was added (forecasts.csv, 4 rows).
Contents are those of results/dataset at commit fcfeb6f: 16 races, 8,018 clean laps, 23 drivers,
teams, power units, FIA limits, model calls and the race-week forecasts. Kaggle cannot make a public
dataset private again, so scripts/export_dataset.py now writes isPrivate false; the README links it.
New versions follow the same steps: export, check git status, kaggle datasets version.

## 2026-12-08: Overtake audit (OA), design and registered predictions, before any data is opened

Question: how much straight-line speed did 2026 Overtake mode give a car that had it, straight by
straight and race by race, compared with (a) the most the power rules allow and (b) what a pass on
that straight needs? The FIA has said it will discuss changes for 2027 with the teams. Nothing in
this entry has looked at speeds by Overtake status; the only data opened so far are rules texts,
press reports and one other analysis, listed below.

Already done by others (checked 2026-12-08):
github.com/znemg/f1-overtake-eligibility-effect-analysis estimates the jump in top speed at the 1 s
threshold for one race, Miami, with a guessed detection point (back straight +4.6 km/h, 95% 1.4-7.8;
top straight -0.7, -4.3 to 2.9). Press: The Race (17 November 2026) reports a peak offset of 10 km/h
for Hamilton on Verstappen at Mexico City and that a pass from 1 s behind on a 1 km straight needs
28.4 km/h at 320 km/h and 34 km/h at 350 km/h. New here: every 2026 race; the FIA's own Detection
Line, Activation Line and Detection Gap per race; Overtake-disabled periods from the FIA
race-control messages; the gap to any car ahead, lapped cars included, as the rule states; and a
rule bound and a needed offset for each straight.

Rules (to be read on rendered pages before the first run; any change is a dated amendment made
before data are opened):
- Sporting B7.2.3 c (Section B Iss 09, read from extracted text): in a race, Overtake is activated
  at the Activation Line if the car was less than the Detection Gap behind another F1 car when it
  crossed the Detection Line, and deactivated there otherwise. It is disabled from the start until
  the leader first crosses the Detection Line, during a Safety Car, in Low Grip Conditions and when
  the Race Director decides (B7.2.2 b-e). Detection Gap, Detection Line and Activation Line are set
  for each race (B7.2.1 b vii-ix) in its FIA Power Unit Information document.
- Technical C5.2.8 (Section C Iss 21, rendered page C64, black): without Overtake, MGU-K power is at
  most 1800 - 5v kW below 340 km/h, 6900 - 20v to 345, zero above; with Overtake, 7100 - 20v kW
  below 355 km/h, zero above; both under the 350 kW cap of C5.2.7. So the two differ only above 290
  km/h, and with Overtake full power lasts to 337.5 km/h. C5.2.10: 0.5 MJ more recharge on an
  Overtake lap.

Data: every 2026 race (not sprints) in configs/rules_2026_races.yaml with OpenF1 car data and a
readable FIA document, dry only; Bahrain (Sepang, wet to dry) is excluded before any data are
opened. Per race: car_data and laps for every car (OpenF1), race-control messages (OpenF1, FIA
wording "OVERTAKE ENABLED" / "OVERTAKE DISABLED"), the FIA document's Detection Gap, Detection Line
D, Activation Line A and centreline length C, and the track's straights from its qualifying
reference lap (the model's track file): full-throttle runs of 400 m or more.

Measurement, per car and lap:
- Time at the Detection Line: from the car's official line crossing nearer to D (the start of the
  lap or of the next one), plus or minus the time its own speed trace takes to cover the distance
  between the line and D (D, or C - D). Gap g: that time minus the latest time any other car crossed
  D before it (lapped cars count).
- Eligible on the stretch from A on that lap to A on the next if g < Detection Gap, Overtake was
  enabled at both crossings (race-control messages; Safety Car and VSC count as disabled until the
  next "OVERTAKE ENABLED"), and the stretch is green. Laps 1 and pit laps are left out.
- Outcome: top speed on each straight inside the stretch. This is the effect of having Overtake
  available, not of pressing it (intention to treat).

Estimator: sharp regression discontinuity in g at the Detection Gap, local linear, triangular
kernel, MSE-optimal bandwidth, robust bias-corrected 95% interval clustered by driver (rdrobust
2.1.2, PyPI), per straight of each race; a straight needs 20 laps on each side inside the bandwidth.
Pooled estimates are inverse-variance weighted. Why this design: being close behind brings a tow
that changes smoothly with the gap, while eligibility switches at the threshold, so the jump
separates Overtake from slipstream; a plain eligible-minus-not difference mixes the two (the Miami
analysis found raw differences of +3.6 to +11.5 km/h where its jumps were -0.8 to +4.6).

Two references per straight, computed before any outcome is opened:
- Rule bound: a point-mass run of the straight with configs/car_2026.yaml from its entry speed on
  the qualifying reference lap, once with each C5.2.8 curve and unlimited energy. The difference in
  top speed is the most the power rules can add with energy to spare (sensitivity: drag area
  +/-10%).
- Needed offset: v^2 x 1 s / L for top speed v and straight length L, the simple calculation The
  Race uses, which gives its 28.4 km/h at 320 km/h on 1 km.

Validation, which must pass before any verdict is read:
- V1: for cars that cross the line within 3 s of the car ahead, the detection-line gap and the gap
  at the official line crossings differ by a median of 0.10 s or less.
- V2: no lap is eligible inside a period the race-control messages mark as disabled.

Registered predictions:
- OA1: pooled over straights whose reference top speed is 300 km/h or more, the jump is positive,
  95% interval above zero.
- OA2: pooled over straights whose reference top speed is below 285 km/h, the 95% interval includes
  zero and the estimate is within +/-2 km/h (the curves differ only above 290 km/h).
- OA3: the jump is below the rule bound on at least 80% of the straights where both exist.
- OA4: the jump is below the needed offset on every straight of 300 km/h or more.
- OA5: Spearman between rule bound and jump across straights is above 0.3.
Reported only: the Miami back straight beside +4.6 km/h; Mexico City laps with Hamilton within the
Detection Gap of Verstappen beside The Race's 10 km/h; a donut check leaving out |g - gap| < 0.05 s.
Code: scripts/fia_pu_info.py downloads the FIA documents; the FIA values go into
configs/overtake_2026.yaml, each read on its rendered page, before any code that opens speeds runs.

## 2026-12-08: Overtake audit, FIA values read and amendments made before any data is opened

The 20 FIA Power Unit Information documents obtained (all 2026 races in
configs/rules_2026_races.yaml except the Dutch Grand Prix, whose document was not found under the
FIA's usual file name, and the Bahrain Grand Prix at Sepang, likewise) were read on their rendered
page 2, and Section B Iss 09 on its rendered pages B64-B66. Values are in configs/overtake_2026.yaml
with a test of their consistency. No speed or lap data has been opened.

Rules confirmed on rendered pages (B64-B66, black text): B7.2.1 b vii-ix (the FIA gives each race's
Detection Gap, Detection Line and Activation Line), B7.2.2 b-e (Overtake disabled before the start
until the leader first crosses the Detection Line; under the Safety Car until all cars have crossed
the Control Line after it enters the pit entry road; in Low Grip Conditions; when the Race Director
decides), B7.2.3 c (activated at the Activation Line if less than the Detection Gap behind another
F1 car at the Detection Line, deactivated there otherwise). These match the registration.

What the documents add, and the amendments they force, made now and before data:
- From Miami (round 4) the race documents split the lap. In "Main Overtaking Zones" a car uses
  Base-Standard, or Base-Overtake when Overtake is active. In the C5.2.8iii sectors every car uses
  an alternative curve (Alt 1: 250 kW up to 310 km/h, then the standard curve) whatever its Overtake
  state. So Overtake can change speed only outside those sectors. Amendment A1: a straight is an
  Overtake-zone straight if the point of its top speed on the reference lap lies outside every
  C5.2.8iii sector, and an alt-zone straight otherwise. OA1 to OA5 apply to Overtake-zone straights.
  New prediction OA6 (placebo): pooled over alt-zone straights, the 95% interval of the jump
  includes zero and the estimate is within +/-2 km/h. Australia, China and Japan have no such
  sectors.
- Monaco and Singapore use race-specific curves ("Rev 1"; Singapore's alt curve is "Alt 2") that the
  documents give only as a chart. Amendment A2: no rule bound is computed for them, so they are left
  out of OA3 and OA5; their jumps are still estimated.
- The Spanish Grand Prix (Madrid) document gives Detection and Activation Lines as "TBC". Amendment
  A3: Madrid is left out. Five documents mark one line "TBC" (Australia, Japan, Britain and Italy
  the Detection Line, Azerbaijan the Activation Line); their published values
  are used, and every verdict is also reported without those five races.
- Amendment A4: Overtake-zone and alt-zone straights get separate pooled estimates; OA2 (below 285
  km/h) and OA6 (alt zone) are both checks that no jump appears where the rules allow none.
- The Detection Gap is 1.0 s in every document read.

Not obtained: the Dutch Grand Prix document. If it is found before the first run that opens speeds,
it is read the same way and added; otherwise the Dutch race is left out.

## 2026-12-08: Overtake audit stage 1 code, before it is run

src/erslens/overtake.py and scripts/overtake_audit.py implement the measurement registered above.
Stage 1 writes no speed by Overtake status: per race, results/overtake/<race>/eligibility.csv (every
car-lap's Detection Line time and gap, the gap at its next Control Line crossing, enabled, usable,
eligible), straights.csv (reference-lap straights with zone, rule bound and needed offset) and
overtake_messages.csv (the race-control messages used), plus results/overtake/validation.csv and
validation.json. Stage 2, the speed jumps, is written only after V1 and V2 pass. Definitions fixed
in the code:
- The gap is to the latest crossing of the Detection Line by any other car (lapped cars count); the
  V1 reference is the same at the next Control Line crossing, from OpenF1 lap start times. V1 is the
  pooled median over all car-laps with a Control Line gap under 3 s, as registered; each race's
  median is reported too.
- Enabled: from each OVERTAKE ENABLED message until OVERTAKE DISABLED, a Safety Car or VSC
  deployment or a red flag; disabled before the first OVERTAKE ENABLED. Messages naming one car are
  ignored. V2 counts eligible stretches from the messages directly, independently of that rule, so
  it can catch a fault in it.
- A stretch (from the Activation Line on lap n to the one on lap n+1) is usable if lap n is not lap
  1, the car pits on neither lap n nor n+1 and does not start lap n+1 from the pits, Overtake is
  enabled from the Detection Line on lap n to the Activation Line on lap n+1, and the gap is known;
  eligible if usable and the gap is under the Detection Gap.
- Straights: full-throttle (98% or more) runs of 400 m or more on the qualifying reference lap, on a
  5 m grid, lap distance scaled to the FIA centreline; a run across the Control Line is one
  straight. Rule bound: entry speed of the run, mid-race fuel, straight-mode drag area (scaled 0.9
  and 1.1 for the sensitivity), energy to spare; zero for alt-zone straights (both cars on the alt
  curve); none for Monaco and Singapore (A2).
Tests: tests/test_overtake.py and tests/test_overtake_audit.py (curves, race-control periods, line
timing, gaps, straights across the line, rule bound, needed offset matching 28.4 and 34 km/h,
eligibility and V2 on a synthetic race).

## 2026-12-08: Overtake audit V1 FAILED on the first race; stage 2 stays blocked

First run (Mexico City only, code 3e114d0): V1, registered as a pooled median |detection-line gap -
Control Line gap| of 0.10 s or less over car-laps within 3 s, came out at 0.208 s over 904 car-laps.
V1 is not met. V2 passed (0 violations). Race control carried the messages the design relies on
(OVERTAKE ENABLED / DISABLED, SAFETY CAR DEPLOYED, RED FLAG; 3 enabled periods); 1,106 stretches
usable, 334 eligible. No speed has been opened.

Diagnosis so far, from results/overtake/mexico-city/eligibility.csv (gaps only): the signed
difference has median +0.001 s (no offset), its median size is about 0.20 s in every band of gap
from 0-0.5 s to 2-3 s, and per-driver medians range from -0.46 s to +0.25 s. Real changes of gap
over the 433 m between the Detection Line and the Control Line would be larger for cars that are
fighting than for cars 2-3 s apart; the even spread and the per-car pattern point instead to timing
noise. Suspected source: OpenF1 date_start, which anchors both the detection time (lap start plus
lap duration) and the V1 reference. scripts/overtake_timing_check.py tests this: with millisecond
lap durations, the next date_start should equal date_start plus lap_duration. What is done next
depends on its result, and any change to the measurement or to V1 will be a dated amendment that
keeps this failure on the record.

## 2026-12-08: Overtake audit amendment A5, made after V1 failed: line crossings from exact lap durations

scripts/overtake_timing_check.py on Mexico City: OpenF1 lap_duration equals Jolpica's lap time on
all 1,364 laps (median and 95th percentile difference 0.000 s), but the next date_start differs from
date_start plus lap_duration by a median of 0.053 s (sd 0.090 s, 5-95% -0.139 to +0.142 s, extremes
-0.55 and +0.58 s), so each date_start carries noise of about 0.064 s. It enters both the detection
time and the V1 reference and alone gives a median |V1 difference| near 0.09 s.

Amendment A5 (decided after the failure, which stays on the record): each lap's Control Line
crossing is rebuilt as a running sum of its car's exact lap durations plus one offset, fitted as the
median of that car's date_starts over each run of consecutive laps with known durations
(erslens.overtake.line_crossings). Both the detection time and the V1 reference use these crossings.
V1's criterion is unchanged: pooled median of 0.10 s or less over car-laps within 3 s. Committed
now: if V1 still fails, no verdict OA1-OA6 is read under this registration, and the audit is
reported as not validated. Test: on a synthetic race with date_start noise of 0.064 s, the rebuilt
crossings are within 0.05 s of the truth (median under 0.02 s).

## 2026-12-08: Overtake audit V1 FAILED again after A5; this registration ends without verdicts

Rerun on Mexico City with A5 (code e55c602): V1 pooled median 0.116 s over 902 car-laps, against the
unchanged 0.10 s. Not met. V2 passed (0 violations); 1,106 usable, 345 eligible. As committed before
the rerun, no verdict OA1-OA6 is read under the registration of 2026-12-08, and the Overtake audit
as registered is reported as not validated. No speed by Overtake status has been opened, here or
elsewhere.

What is learned: rebuilding the crossings from exact lap durations removed most of the difference
(0.208 to 0.116 s). What remains mixes two things V1 cannot tell apart: the real change of a gap
over the 433 m between the Detection Line and the Control Line, and the error of timing a car at the
Detection Line from its own speed trace. V1 as designed compares gaps at two different places, so it
would fail even with perfect timing if gaps change by about a tenth over that distance. That was a
design error in V1, found only on the data. Any continuation is a new registration, labelled as made
after this failure and before any outcome is opened.

## 2026-12-12: Power-unit health monitor (PH), labels and design registered before any telemetry is opened

Question: can public telemetry tell a power-unit or battery problem apart from planned super-clipping
and from bad data, on the lap it starts or before? No speed, rpm or lap data has been opened for this
entry; the only data read are FIA documents and the press reports listed in
configs/pu_incidents_2026.yaml.

Already done by others (checked 2026-12-12): no public work found that detects power-unit faults from
F1 telemetry. arXiv 2603.01290 models ERS use with an HMM-POMDP on synthetic data only;
github.com/Devesh6996/f1-energy-strategy and the ETH Onder group (arXiv 2512.21570, 2602.23056) plan
energy use, they do not look for faults.

Labels (configs/pu_elements_2026.yaml, configs/pu_incidents_2026.yaml, tests/test_pu_elements.py):
- The FIA's "PU Elements used per Driver up to now" counts for 22 races (Australia has none), read
  from the documents' text; the Bahrain document is under "bahrain_grand_prix_in_malaysia", the name
  scripts/fia_pu_info.py could not find. Two things the counts show before any telemetry:
  the counts follow the car, not the driver (Lawson, Tsunoda, Hirakawa and Camara carried the
  history of the car they drove), and the documents move one exhaust from car 12 to car 63 between
  the Dutch and Italian races with the team total unchanged.
- Seven car-incidents that a team described (four grade A in a race). For none of them do the counts
  show a new energy store in the window right after the race, and only Norris at Monaco shows any new
  part there. Four show new parts one race later (Russell in Canada and at Sepang, Antonelli at
  Barcelona, Norris in China); Piastri in China shows none in either window. Russell's Canada battery,
  with heat damage, is followed by a new energy store only three races later (Austria to Britain). So the counts are lagged and partial (a
  team can refit a used element, and a planned change looks the same); they are a secondary check, and
  the incident list with its laps is the ground truth.

Data: OpenF1 car_data (speed, rpm, n_gear, throttle), laps and race-control messages for the races
with a grade-A in-race incident: Canada, Monaco, Barcelona, Bahrain (Sepang, wet to dry, kept because
two incidents are there). Controls, chosen now: Miami, Belgium, Hungarian Grand Prix; before the run
they are checked in the press for a reported power-unit problem, and one that has one is replaced by
a dated amendment.

Signal, per car, lap and straight (full-throttle runs of 400 m or more from the track file, as in the
Overtake audit), only where the car is below 290 km/h, where the Overtake and standard MGU-K curves
are the same (C5.2.8), so Overtake cannot cause an alarm:
- s1: time to cover the straight's fixed distance band, minus the car's own median over its previous
  five green laps on that straight.
- s2: s1 minus the teammate's s1 on the same lap (cancels track, wind, fuel and planned clipping that
  both cars share).
- s3: rpm / speed in the gear used, against the car's own median; a jump here with no change in s1 is
  bad data, not a fault.
Laps the finding-4 cleaning removes are classed "bad data" and never "fault". Lap 1, pit laps and
laps under Safety Car, VSC or red flag are left out.

Detector: Bayesian online change-point detection (Adams and MacKay 2007) on s2 per car, Student-t
predictive, constant hazard 1/50 laps. Alarm when the posterior probability that a change happened
within the last 2 laps is above 0.5 on two laps in a row. Baseline for comparison: an isolation forest
on (s1, s2, s3) fitted on the car's earlier green laps of the same race, contamination 0.02.

Problem lap: the lap the report gives; for a retirement with no lap given, the lap after the car's
last completed lap in the FIA classification; for Hadjar at Sepang, the last two laps before the
Safety Car.

Validation, which must pass before any verdict is read:
- V1: the finding-4 cleaning removes the last five laps of each car at no more than twice the rate it
  removes other laps; otherwise the cleaning is amended first, since faults come late.
- V2: every label value is checked on the rendered FIA page; any change is a dated amendment.

Registered predictions:
- PH1: the right car is flagged within the 3 laps up to and including the problem lap in at least
  2 of the 4 grade-A in-race incidents (a sudden battery kill may give no warning).
- PH2: no more than 1 alarm per race on cars with no reported problem, in every pilot and control race.
- PH3: on laps where both teammates clip (the dataset's clipping flag), the alarm rate is at most 1.5
  times the rate on other green laps.
Reported only: the isolation forest beside the change-point detector; Russell at Sepang (grade B, under
the Safety Car); every alarm with its lap and the counts' windows. Four events cannot show that the
monitor works in general; a pass is a reason to run it on every 2026 race, with its counts and exact
binomial intervals, and nothing more.

## 2026-12-12: Power-unit health monitor, V2 done on the documents' text; two Australia entries added

V2 was registered as a check of every label value on the rendered FIA page. The browser used here
downloads FIA PDFs without displaying them, so the check was a second, separate read of each
document's text, compared with configs/pu_elements_2026.yaml by script, not a visual check.

All 22 "PU Elements used per Driver up to now" documents agree with the config in every count (22
cars, 7 elements), every car number and stand-in driver, and every document number, date and time.
The Bahrain in-weekend Documents 14 and 30 agree too.

The Australia in-weekend list was incomplete: it had Document 52 only. Documents 34 (Russell: ES,
PU-CE, PU-ANC, 7 March) and 56 (Antonelli: PU-ANC, 8 March) are added; both already show in the
China counts, so no count changes. Document 56 gives Antonelli's previously used PU-ANC as 2, which
nothing earlier supports; the counts keep China's figure. No label, incident window or prediction
changes. No telemetry has been opened.

## 2026-12-12: Power-unit health monitor, amendment A1 and the pilot code, before any telemetry is opened

In-weekend parts lists, now read for all four pilot races: Canada (Documents 16, 29, 65, 89), Monaco
(19, 33, 46; Document 12 was recalled) and Barcelona (15, 18, 32) join Australia and Bahrain in
configs/pu_elements_2026.yaml. Every entry shows up in the next "up to now" counts except Stroll's
Monaco PU-ANC (Document 19, "previously used 4"; Barcelona still counts 4), kept as not_in_next.

Correction to the first entry of today: "only Norris at Monaco shows any new part there" was wrong,
since Hadjar at Sepang shows a new ICE too. Both were fitted before the race (Monaco Documents 33 and
46; Bahrain Document 14), so for the seven original incidents no part fitted after the incident shows
in the window right after the race. Russell's Canada window after (MGU-K, PU-ANC) was fitted at
Monaco on the Friday (Document 19).

A1, control races. The press check found a reported power-unit problem in Belgium (Russell, lap 1:
"the battery decided not to recharge at Turn 1"), so the registered rule replaces it. The next races
checked carry such reports too (Dutch: both Haas cars retired amid reported Ferrari power-unit
concerns; Italian: Stroll had "energy issues at the beginning" before retiring with a hydraulic
problem), and the season page lists power-unit or battery failures in several early rounds, so a clean
replacement is not on offer. Amended rule: the controls stay Miami, Belgium and
Hungarian Grand Prix, and PH2's "cars with no reported problem" becomes cars that Jolpica classifies
as finishers and that are not in the incident list. Retired cars are left out of PH2 whatever the
stated cause (Miami: Hulkenberg, "technical issue"; Hungary: both Cadillacs, a suspected gearbox and
an unstated cause); their alarms are reported. In the reports read, no finishing car in the three
controls had a power-unit problem.

A1, incidents. Three entries added as grade B, which now also covers a problem only the driver
described: bel-rus (above), bar-alo (Alonso at Barcelona, "a battery problem", lap not given) and
mon-ver (Verstappen at Monaco, failure on the formation lap). PH1 still counts the four grade-A
in-race incidents. Alonso's Barcelona window right after the race holds a new ES, PU-CE, MGU-K and
PU-ANC, the first listed incident with a new energy store there.

Pilot definitions, fixed in code before the run (src/erslens/pu_health.py,
scripts/pu_health_pilot.py, configs/pu_health_2026.yaml):
- Reference: the fastest valid qualifying lap from OpenF1; each race lap's integrated distance is
  scaled to its length. Straights as in the Overtake audit (400 m or more flat out); one that crosses
  the control line is dropped. Band: from the straight's start to where the reference first reaches
  280 km/h, kept if 200 m or longer. A car's band time counts only if it is flat out through the band
  (the project's full-throttle mask), stays below 290 km/h and has no gap over 60 m.
- s1 per band: band time minus the median of the car's previous five usable laps on that band (usable:
  green and not bad data). s1 and s2 are summed over the bands valid for both teammates on a lap where
  both laps are usable. s3: median rpm/speed in the highest gear with three or more samples in the
  valid bands, relative to the median of the previous five usable laps in that gear.
- Neutralised laps: any lap overlapping a Safety Car, VSC or red-flag period, which runs from its
  race-control message to the first later message saying IN THIS LAP, ENDING or TRACK CLEAR, or a
  green or clear track flag. Bad data: the finding-4 cleaning (lap_quality on the longest flat-out
  straight that does not touch the line), without the 107% pace filter.
- Detector: BOCPD with a Normal-Gamma prior (mean 0, kappa 0.1, alpha 1, beta 0.01 s^2) and hazard 1/50.
  The state is the length of the current segment counting the newest lap, so "a change within the last
  2 laps" is P(length <= 2). Alarm on a lap when that is above 0.5 on it and on the car's previous
  detector lap, and the mean s2 of those two laps is above the median of all earlier s2 (slower than
  the teammate), with at least three earlier laps. Consecutive alarms are one episode: PH2 counts
  episodes, PH1 and PH3 use alarm laps.
- Because s1 is taken against the previous five laps, a lasting loss shows in s2 as a step of about
  three laps that then fades; the detector is built for the onset. A teammate's pit stop can raise a
  car's s2 for a few laps in the same way, and any alarm that causes counts against PH2.
- Isolation forest (reported only): numpy, 100 trees, a subsample of up to 256, fitted on the car's
  earlier detector laps (10 or more), flagging a lap whose score is above the 98% quantile of the
  training scores; seeded by car number and lap.
- Problem laps: can-rus 30; mon-nor 45; bar-ant the laps Jolpica says it completed, plus one; bah-had
  the last lap completed before the Safety Car deploys. If the Sepang race had more than one Safety
  Car, it is the first one after a VSC under which Hadjar pitted (he pitted under the VSC after Albon
  stopped, then the Safety Car came out; motorsport.com). If no Safety Car fits, the script stops
  before any verdict and an amendment fixes it.
- PH1: an alarm on a lap from P-2 to P; an incident car with no data counts as not flagged. PH3: cars
  counted in PH2, detector laps where both teammates have a row in results/dataset/laps.csv, laps
  where both clip against the rest; 0 against 0 passes, any alarm on clipping laps against none on
  the rest fails. V1: pooled over the seven races on green laps, each car's last five green laps
  against its others. If V1 fails the script writes only the V1 counts and reads no prediction.

Tested only on synthetic laps (tests/test_pu_health.py, tests/test_pu_health_pilot.py). No speed,
rpm or lap data for these races, and no row of laps.csv for them, has been opened.

## 2026-12-12: Power-unit health monitor, first run stopped at the Sepang rule; VSC wording fixed before any verdict

The first run (commit 2673ebe, pushed first) printed each race's bands and neutralised periods and
stopped at the Hadjar rule, as designed. No signal, alarm or check was printed or saved.

Cause: the 2026 race-control feed says "VSC DEPLOYED" and "VSC ENDING", not "VIRTUAL SAFETY CAR
DEPLOYED", so no VSC was found in any race, and laps under one would have counted as green. The
registered rule (laps under a VSC are left out) is unchanged; the code now reads both wordings.

The race-control messages and classifications (read without telemetry) show VSCs in Canada on laps
31-32, 46 and 53-54 and in Barcelona on laps 41-42 and 63-65. At Sepang: Safety Car on laps 9-12, a
VSC from lap 43 (Albon stopped; classified with 41 laps), and a Safety Car on laps 45-51. Hadjar
pitted on laps 9 (under the first Safety Car), 31 and 44 (under the VSC). The registered rule
therefore picks the second Safety Car, and the problem lap is 44, his last lap completed before it.
Stated before any result: lap 43 (VSC) and lap 44 (pit) are left out of the detector, so for bah-had
PH1 can only be met by an alarm on lap 42. The restart laps he described (52 and 53) fall outside the
window; any alarm there is reported only. Other problem laps from the classification: Russell in
Canada 30 (29 laps classified, matching the report), Antonelli at Barcelona 62 (61 laps).

Not monitored, by the registered teammate rule: Lawson in Canada (Lindblad did not start) and
Hadjar at Monaco (Verstappen stopped on the formation lap).

## 2026-12-12: Power-unit health monitor, pilot verdicts

Run on the pushed commit 1d9bb57, on all seven registered races. Every race's neutralised periods
were found. At Sepang the rule picked Hadjar's second Safety Car (from 09:58:26 UTC), so his problem
lap is 44, as stated in the entry before this one. Lawson in Canada, Hadjar at Monaco and Antonelli
in Belgium were not monitored, because their teammates have no race laps.

| Check | Result | Verdict |
|---|---|---|
| V1 | the cleaning rejected 0.470 of the last five green laps (745) and 0.484 of the others (6196) | pass |
| PH1 | 0 of 4 grade-A incidents flagged within 3 laps of the problem lap | **fail** |
| PH2 | 0 alarm episodes on cars with no reported problem, in every race | pass |
| PH3 | alarm rate 0.000 on 198 laps where both teammates clip, 0.000 on 96 other laps | pass |

The registered detector did not find the reported incidents, and this verdict stands. It raised no
alarm on any car on any lap, so the PH2 and PH3 passes show only that it was silent, not that it
tells a fault from planned clipping. Reported only: the isolation forest flagged 3 laps on cars
with no reported problem and none on incident cars. V1 also shows that the cleaning rejects about
half of all green laps, late or not.

Anything changed after this point is exploratory. A changed detector has to be registered again and
judged on races outside these seven. The first exploratory step is scripts/pu_health_diagnose.py,
which reads only the pilot's output and reports, per car, how many laps the detector saw, how much
s2 moves from lap to lap, and the largest change probability it reached.

## 2026-12-12: Power-unit health monitor, exploratory: the detector barely saw the races

Exploratory, after the verdicts above, from the pilot's own output (results/pu_health). The
detector received 454 car-laps out of 6941 green car-laps (6.5%): none in Barcelona or Hungary
(the cleaning rejected all 1297 green laps there), 10 in Bahrain and 12 in Belgium. A car had a
median of 7.5 detector laps in the race, scattered rather than consecutive.

None of the four grade-A incidents had a detector lap inside its window. Russell's last one in
Canada was lap 27 (window 28 to 30), Norris at Monaco and Hadjar at Sepang had none, and Barcelona
had none at all. So PH1 could not have been met by any detector on this input; the failure is about
coverage before it is about detection. The verdict above still stands, and the lesson for a new
registration is that coverage of each incident window has to be a precondition checked like V1.

Where the detector did run, s2 moved by a median of 0.17 s from one lap to the next, and the
largest change probability on any car was 0.28 (median 0.06), against an alarm level of 0.5.

Next: scripts/pu_health_funnel.py counts, per race, the laps left after each step (green, cleaning,
a valid band, the own five-lap reference, a teammate on the same lap) and why bands were refused.

## 2026-12-12: Power-unit health monitor, exploratory: where the laps were lost

Exploratory, from scripts/pu_health_funnel.py on the seven pilot races. Of 6941 green car-laps,
3590 survived the Finding-4 cleaning, 1798 had at least one valid band, 1304 had the car's own
five-lap reference and 454 reached the detector with a teammate on the same lap.

- The cleaning was written for the longest straight of a race and rejects whole laps. In Hungary it
  rejected all 1297 green laps (no flat-out run 463, no braking 343, data ending before braking 281).
  Elsewhere most rejections are telemetry gaps anywhere from the start of the lap to the braking point
  of that one straight, not only on the straights the monitor uses.
- The fixed distance bands start where the reference lap starts its straight, but most cars are still
  on part throttle a few metres in: a median of 7 to 32 m into the band in Canada, Monaco, Miami and
  Belgium, and 53 m in Bahrain. In Barcelona the only band (3825 to 4230 m) was refused on all 624
  clean laps because drivers lifted about 397 m in, before the braking zone (lift and coast); in
  Bahrain two of three bands were refused on 98% of laps.
- The own five-lap reference and the same-lap teammate then removed three quarters of what was left.

So the pilot measured the cleaning and the band rule more than the cars. The pilot verdicts stand.

## 2026-12-12: Power-unit health monitor, amendment A2, new incidents and a redesigned detector registered before any telemetry of the test races is opened

The seven pilot and control races are now development races: their telemetry has been opened and
their four grade-A incidents have been seen, so they cannot judge a redesign. A2 is developed on them
and judged once on the sixteen other 2026 races (configs/pu_health_2026.yaml, a2.test_races), whose
telemetry has not been opened for this monitor.

New labels (configs/pu_incidents_2026.yaml, read 2026-12-12 on the linked pages; laps completed from
the formula1.com 2026 race results the same day). The search covered all sixteen races, in team and
power-unit maker reports first and the press after; it is not exhaustive.
- Monitored, grade A: Verstappen in China (ERS cooling, 45 of 56 laps), Stroll in Austria (Honda
  retired the car after "unusual battery data"; its race report places the problem at the Turn 1 exit
  on lap 45), Stroll in Sao Paulo (Honda: "an ERS issue ... on Lap 30"), Alonso in Qatar (battery
  failure, lap 34; the lap is from karlobag.eu's account of Honda's report, matching the 34 laps
  completed). Three of the four are Honda-powered Aston Martins, so this test leans on one maker.
- Grade A but not monitorable: both Aston Martins in Mexico City (ERS cooling, pitted at the end of
  lap 3, out after 5 laps), before any detector could have reference laps.
- Grade B, kept so they are not counted as healthy: Bottas in the United States (suspected power unit,
  48 laps by one source and 51 by another), Russell in Azerbaijan (no turbo after lifting for a late
  yellow, won), and two Alonso stops where he suspected the engine and Honda found nothing in the data
  (Azerbaijan, Las Vegas).
- Not incidents: Hadjar in Australia (a power-unit failure in the press only; Australia has no parts
  document and he did not finish, so he is neither monitored nor healthy); Colapinto's energy-store
  failure in Singapore was in the Sprint; drivers running short of battery energy (Russell and
  Hamilton in Japan, Antonelli on the last lap in Las Vegas, Russell in Abu Dhabi) is planned energy
  management and those cars stay healthy, which is what PH2 and PH3 must tolerate. Reports found for
  Singapore (Hadjar), Italy (Verstappen) and Britain (Russell) were from earlier seasons.
- The FIA counts agree with the lag found before: car 18 shows a new energy store and control
  electronics one race after Austria and one race after Sao Paulo, car 3 a new MGU-K one race after
  China; nothing follows Qatar because Abu Dhabi is the last document.

Problem laps (a2.problem_lap): 45, 30 and 34 as reported; China by the original rule, the lap after
the last completed lap (46). The run stops if the classification it fetches gives a different number
of laps completed for any of the four (a2.laps_completed).

Signal, replacing the distance bands and the Finding-4 cleaning:
- Gates, per race and straight (straights of 400 m or more from the race's reference lap, as before):
  on every green, non-pit lap of every car take the longest run inside the straight with full
  throttle and no brake. The lower gate is the 90th percentile of the speed at the run's first sample
  plus 10 km/h, rounded up to 10 km/h; the upper gate is the 10th percentile of the run's highest speed
  minus 10 km/h, rounded down to 10 km/h, and at most 280 km/h (below 290 km/h, where Overtake and the
  standard MGU-K curve are the same). A straight is used if the gates are at least 40 km/h apart. This
  places both gates inside the flat-out part of the straight, after the corner exit and before any
  lift and coast.
- Gate time: from the speed first reaching the lower gate to first reaching the upper gate, by linear
  interpolation, valid only if both crossings lie inside the flat-out run, no two samples between
  them are more than 60 m apart, and the speed is not stale between them (four equal samples in a
  row more than 15 km/h below the run's peak, the Finding-4 rule applied only here). Bad data is
  judged only inside the gate, never by whole-lap cleaning. A lap whose flat-out run ends below the
  upper gate is recorded as "short", not as bad data (fewer than one lap in ten by construction);
  short laps are reported per car and V1 counts them as rejected, since a failing car may be one.
- s1: gate time minus the car's median over its previous five valid gate times on that straight.
- s2: s1 minus the median s1 of the other cars with a valid s1 on the same straight and lap number,
  if there are at least five (the field replaces the teammate: it cancels track, wind and rubber the
  same way, survives a teammate's retirement, as in Qatar after lap 25, and one other failing car
  barely moves a median of five or more).
- x, per car and lap: the mean of s2 over the straights valid on that lap.

Detector: the pilot's change-point detector on x, with the same hazard (1/50), alarm rule and
MIN_EARLIER (3). Its prior scale is set on the development races to the median, over cars, of the
standard deviation of x's lap-to-lap differences divided by the square root of 2. Baseline, reported
only: the isolation forest on (mean s1, x).

Development: the code runs first on the seven development races and reports coverage per race and per
incident window. The values above (percentiles, the 10 km/h margins, the 40 km/h minimum, five other
cars, five reference laps) may be changed once, in one dated entry before any test race is opened,
and only to reach coverage; no value is chosen by looking at alarms on incident cars. Then they are
frozen with the prior scale.

Checks on the test races, which must pass before any prediction is read; if one fails, no prediction
is read and this registration ends:
- V1: the gate rules reject each car's last five green laps at no more than twice the rate of its
  other green laps, pooled.
- C1 (coverage): at least half of all green car-laps get an x, and at least 3 of the 4 monitored
  incidents have an x on a lap of their window with at least four earlier x laps.

Registered predictions on the test races:
- PH1: the right car is flagged within the 3 laps up to and including the problem lap in at least
  2 of the 4 monitored incidents. The pit-in lap of a retirement has no x, so the window may hold only
  two laps; a sudden failure, as Sao Paulo is described, may give no warning.
- PH2: alarm episodes on healthy cars (classified finishers with no listed incident in that race) are
  at most 0.05 per car per race, pooled over the sixteen races, about one per race; the per-race counts
  and an exact Poisson interval are reported. The pilot's "at most one in every race" is replaced
  because over sixteen races it would turn one noisy race into a failure of the whole monitor.
- PH3: on the car's laps with the dataset's clipping flag set (planned clipping), the alarm rate is at
  most 1.5 times the rate on its other green laps, pooled. The pilot compared laps where both
  teammates clip; with the field as reference, the car's own flag is the comparable case. The
  dataset (results/dataset/laps.csv) has the flag for nine of the sixteen test races (China, Japan,
  Austria, Netherlands, Italy, Spain, Azerbaijan, Singapore, United States), so PH3 is judged there.

Reported only: the isolation forest; the Mexico City and grade-B cars with their x traces; the
energy-management cases above; the development results. Four incidents cannot show that the monitor
works in general; a pass is a reason to run it on the 2027 season as it happens, registered in the
same way, and nothing more.

## 2026-12-13: Power-unit health monitor, A2 code, before it is run

scripts/pu_health_a2.py and src/erslens/pu_gates.py implement amendment A2. No race data has been read
with this code. Where the registration left a detail open, the code settles it as follows, and these
choices are fixed with the rest:
- Straights are the pilot's: 400 m or more on the race's reference lap, and a straight that crosses the
  control line is left out, because a lap's telemetry ends at the line.
- The flat-out run is the longest, by distance, of the unbroken full-throttle, no-brake runs inside the
  straight; its start speed is the speed at its first sample. Gates use every green lap of every car.
- A crossing counts as inside the run only if both samples that bracket it belong to the run. Each gate
  reading on a green lap is ok or one of: short (the run's top speed is below the upper gate), outside,
  gap, stale, no_run (no full-throttle sample in the straight), missing (the lap does not cover the
  straight). V1 counts every reading that is not ok as rejected, per lap and straight, with each car's
  last five green laps found by lap number.
- C1's denominator is the green laps that have telemetry, the funnel's "green" count (6941 on the
  development races); a lap has an x if at least one straight gives it an s2.
- The detector's prior is the pilot's Normal-Gamma prior (0, 0.1, 1, beta) with beta set so that
  sqrt(beta / alpha), 0.1 s in the pilot, equals the prior scale. The prior scale uses the sample
  standard deviation and the car-races with at least three x values.
- PH2's denominator is the healthy car-races with at least five x laps, the fewest on which the alarm
  rule can fire. PH3 uses the healthy cars' x laps that have a flag in results/dataset/laps.csv,
  matched by race date and driver.
- The development run prints gates, coverage, incident windows, V1, C1 and the prior scale, and never
  runs the detector. The test run refuses to start, before it reads any data, until this log has a dated
  entry whose heading says "A2 values frozen" and configs/pu_health_2026.yaml has a2.prior_scale.

## 2026-12-14: Power-unit health monitor, A2 development run and its one change of a value, before any test race is opened

The development run (scripts/pu_health_a2.py on the seven development races, 2026-12-14) did not run
the detector, so no alarm has been seen. V1 passes: the gate rules reject 0.104 of 732 gate readings
on each car's last five green laps and 0.105 of 6127 on its other laps. Coverage is 3236 of 6941 green
car-laps (47%), below the 50% that C1 needs; 3 of the 4 incident windows are ready; the prior scale is
0.101 s. Canada (89% of green car-laps with an x), Monaco (81%), Bahrain (77%) and Miami (85%) are
covered; Barcelona, Belgium and Hungary have no straight that passes the gate rules.

Why, from the gates of each straight (results/pu_health_a2/development/summary.json):
- Belgium: the lower gate is 320 km/h on two straights and 270 km/h on the third, where the upper gate
  is 280 (the registered cap) and 250 km/h, so at least one run in ten starts above 300 km/h on the
  first two. The cap keeps Overtake out of the signal and is not among the values that may change, so
  Belgium stays uncovered.
- Hungary: lower gates of 300 and 310 km/h against upper gates of 160 km/h. The run starts and peaks
  do not form one pattern, and the pilot's cleaning also found no usable Hungary lap; the gate table
  alone cannot say why. No listed value fixes it, so Hungary stays uncovered.
- Barcelona: the second straight's lower gate (260 km/h) is above its upper gate (220 km/h), as
  expected from the lift before braking found by the funnel. The first straight (2885 to 3305 m) has
  gates at 240 and 270 km/h, 30 km/h apart, below the 40 km/h minimum.
- Also below 40 km/h apart: Bahrain 230-250 and 200-220 km/h, Miami 240-240 km/h.

The one change: a straight is used if its gates are at least 30 km/h apart, not 40. On the development
races it adds one straight, Barcelona's first, and moves no gate. It is the smallest change of a
listed value that can reach coverage: Barcelona has 1040 green car-laps, and the covered races give an
x to 77 to 89% of theirs. Changing a margin or a percentile instead would move every gate on every
straight. Nothing else changes. The development run is repeated with this value, and the values are
then frozen with that run's prior scale in the next dated entry; if coverage is still below 50%, that
entry says so and no value changes again.

## 2026-12-14: Power-unit health monitor, A2 values frozen, before any test race is opened

The development run was repeated with gates that need to be 30 km/h apart (commit 5c89cfd), and again
did not run the detector, so no alarm has been seen on any race. Barcelona's first straight (2885 to
3305 m, gates 240 and 270 km/h) is now used and gives an x to 862 of its 1040 green car-laps (83%); no
other straight or gate changed, and Belgium and Hungary stay uncovered. V1 passes: the gate rules
reject 0.099 of 841 gate readings on each car's last five green laps and 0.098 of 7058 on its other
laps. C1 passes: 4098 of 6941 green car-laps have an x (59%), and all 4 incident windows are ready. The
prior scale, the median over car-races of sd(lap-to-lap change in x)/sqrt(2), is 0.0988 s (0.101 s in
the first run).

From here no value changes. Frozen: the values in src/erslens/pu_gates.py at 5c89cfd (percentiles 0.90
and 0.10, margin and rounding 10 km/h, cap 280 km/h, minimum gap 30 km/h, longest gap 60 m, stale after
4 equal speeds more than 15 km/h below the run's peak, previous-5-lap reference, at least 5 other cars,
C1 at 50% with 3 ready windows), the pilot's detector settings in src/erslens/pu_health.py (hazard
1/50, alarm probability 0.5 on two steps in a row, at least 3 earlier steps, the prior's shape), and
a2.prior_scale 0.0988 s in configs/pu_health_2026.yaml, as printed by the run. The test run on the
sixteen test races is made once, as registered: if V1 or C1 fails there, no prediction is read and this
registration ends; a fast circuit can leave a test race uncovered, as Belgium was, and that is part of
the result.

## 2026-12-14 (later): Power-unit health monitor, A2 test run stopped at Australia's lap table; Australia not loaded, before any test result

The first test run (commit 1f454a0) stopped on its first race: OpenF1's lap table for the 2026
Australian race holds 45 of the 1,003 laps Jolpica times, and erslens.openf1 refuses a race below 90%.
It stopped before any telemetry was read, so no gate time, x, check or alarm exists for any test race,
and nothing was written to results/pu_health_a2/test. This lap table has been known to be incomplete
since 2026-10-30, when the rule that such a race is reported as not loaded was made; the A2
registration listed all sixteen races without applying that rule, an oversight.

Amendment, made before any test result exists: Australia is listed in a2.not_loaded and reported as not
loaded, as the 2026-10-30 rule does for every other analysis. It has no registered incident (Hadjar's
failure there was ruled out above), and it is not among the nine races where PH3 is judged, so PH1 and
PH3 are unchanged; V1, C1 and PH2 are taken over the fifteen other test races. So that no other race
can fail this way after some races are loaded, the test run now checks the lap table of every test race
before it reads any telemetry, and stops with every incomplete race listed (exit 2) for a dated
amendment to settle. No frozen value changes. The test run is started again.

## 2026-12-15: Power-unit health monitor, A2 test run: V1 passes, C1 fails, registration ends

The registered test run was made once, on commit ac7bbeb, over the fifteen loaded test races (Australia
not loaded, entry above). Every lap table loaded and every laps-completed count matched its
registration.

| Check | Result | Verdict |
|---|---|---|
| V1 | gate rules reject 0.117 of 2,149 gate readings on each car's last five green laps, 0.121 of 17,191 on its other laps | pass |
| C1 share | 8,971 of 15,053 green car-laps have an x (60%), at least 50% needed | pass |
| C1 windows | 1 of 4 incident windows ready, at least 3 needed | fail |

Only qat-alo was ready (x on laps 32, 33 and 34). China, Austria and São Paulo, the races of chn-ver,
aut-str and sao-str, had no usable straight, so no car there has an x; Japan had none either. The
other eleven races had 71% to 88% of their green car-laps with an x.

C1 failed, so, as registered, the detector was not run, no alarm exists for any test race, and PH1,
PH2 and PH3 have no verdict. This registration ends here. The run wrote results/pu_health_a2/test/
summary.json, which holds gates and coverage and nothing from the detector.

The sixteen test races have now been read for gates and coverage, though never by the detector. Any
change to A2 from here is exploratory: it can be developed on 2026 races, but a confirmatory test has to
be judged on races whose telemetry has not been read, which in practice means 2027 races. Why four of
the fifteen races had no usable straight is read next from the gate table, as an exploratory note.

## 2026-12-15 (later): Power-unit health monitor, exploratory: why four A2 test races had no usable straight

Exploratory, read after the registration ended; nothing here changes A2 or any verdict. Gate table from
results/pu_health_a2/test/summary.json (gates and coverage only; the detector never ran):

| Race | Straight (m) | Lower gate | Upper gate | Reason not used |
|---|---|---|---|---|
| China | 1000-1445 | 250 | 250 | gates equal |
| China | 1640-2260 | 220 | 220 | gates equal |
| China | 3315-4640 | 300 | 280 (cap) | lower above upper |
| Japan | 1790-2245 | 270 | 240 | lower above upper |
| Japan | 2985-3720 | 290 | 250 | lower above upper |
| Austria | 505-1235 | 300 | 280 (cap) | lower above upper |
| Austria | 1450-2045 | 290 | 280 (cap) | lower above upper |
| Austria | 3085-3545 | 290 | 270 | lower above upper |
| São Paulo | 710-1205 | 280 | 280 (cap) | gates equal |

On no straight of these four races do the cars share a 30 km/h band of flat-out acceleration below
280 km/h. Two things close it. The lower gate follows the 90th percentile of the speed where each lap's
flat-out run starts, so when one run in ten starts late (a part-throttle corner exit, or a run split by a
short lift) the gate rises to 290-300 km/h, as in Austria and on China's back straight. The upper gate
follows the 10th percentile of each run's peak, so when one run in ten ends early it falls, as in Japan;
and it can never pass 280 km/h, the cap that keeps gate times below 290 km/h, where Overtake and the
standard MGU-K curve are the same. The same cause lost Belgium and Hungary in development. Three of the
four registered incidents happened on these circuits, so the method was blind where it was needed.

Lesson for any later design: one shared gate per straight, set from the tails of every car's runs, fails
on power-limited and fast-entry circuits. A design that uses each lap's own flat-out run over whatever
range below 280 km/h it covers, compared with the field at the same speeds, would not need every car to
share a band. Such a design is new work: it can be developed on 2026 races, and judged only on races
whose telemetry has not been read.

## 2026-12-15 (later): Power-unit health monitor, A3 registered before any code: binned acceleration against the field, one-sided CUSUM, judged on the 2027 races

The question is unchanged from 2026-12-12: can public telemetry tell a power-unit or battery problem apart
from planned energy management and from bad data, on the lap it starts or before? A2 ended at C1. A3 is a
new design, made after every 2026 race has been read for gates, so it is developed on 2026 races and judged
only on 2027 races, whose telemetry does not exist yet. No A3 code exists and no data has been read for it.

Why this design, and what was weighed against it:
- Signal: the method of bins, the standard way to measure a machine's power curve from field data (IEC
  61400-12-1, wind turbines). Measurements are grouped into fixed speed bins and compared bin by bin, so each
  lap counts for whichever bins its own flat-out run covers, and no straight needs a speed band that every
  car shares, which is what A2 lacked on four test circuits.
- Reference: the other cars on the same lap, straight and bin. As in engine condition monitoring, where a
  measurement becomes a deviation from what a reference expects in the same conditions, the field is the
  reference here: track, wind, rubber, fuel load and every power limit that applies to all cars alike
  (the 2027 speed curves of FIA-F1-DOC-111, the power-limited sectors) cancel without being known.
- Detector: a one-sided CUSUM (Page 1954), the standard monitor for a lasting shift in process control. A
  fault only makes a car slower, so one side is enough; it has one threshold, set from a stated false-alarm
  rate, and for that rate it is the fastest detector of a shift of the size it is tuned to (Lorden 1971,
  Moustakides 1986). A2's change-point detector needed a tuned prior and gave a probability that is harder
  to hold to a false-alarm budget.
- Rejected: a physics model of each car (power from speed, acceleration, mass and drag area), because mass,
  drag area and the 2027 curves are not public; machine-learning anomaly detectors (isolation forest,
  autoencoders), because about eight monitorable incidents a season can neither tune nor validate them and
  an engineer cannot read why one fired; A2's shared gates, for the reason in the entry above.

Rules it rests on (2027 Section C, read on rendered pages, entry of 2026-12-03): the MGU-K may give 350 kW
when Overtake is active in the race, 300 kW when it is not, 250 kW in power-limited periods on specified
sectors, under further speed curves in FIA-F1-DOC-111. So in 2027 Overtake changes the power at every
speed, not only above 290 km/h as in 2026, and staying below 290 km/h no longer keeps it out. The field
cancels what all cars share, but not Overtake, which some cars have on a lap and others do not, so laps
where a car may have had it are left out. The rule assumed is 2026's (Sporting B7.2.3 c: active if less
than the Detection Gap behind another car at the Detection Line). The 2027 Sporting Regulations' Overtake
articles are read on rendered pages before the first 2027 race; if they differ, a dated amendment is made
before any 2027 telemetry is read.

Data: OpenF1 car_data (speed, throttle, brake), laps, stints and race-control messages; laps completed
from the FIA classification; the Detection Gap from each race's FIA Power Unit Information document
(1.0 s in every 2026 document read; 1.0 s where a 2027 document is not found).

Signal, per car and lap:
- Green lap: not lap 1, not a pit-in or pit-out lap, not under Safety Car, VSC or red flag, not in Low Grip
  Conditions declared by race control, and no car on intermediate or wet tyres during it.
- Clear lap: a green lap on which the car could not have had Overtake. Its gap to the car ahead on the road
  (lapped cars included; crossings from exact lap durations, amendment A5 of the Overtake audit) is at least
  the Detection Gap plus 1.0 s at the Control Line crossings that start laps n-1, n and n+1, or race control
  has Overtake disabled from the start of lap n-1 to the end of lap n. The Detection Line can lie anywhere,
  so the Overtake state anywhere on lap n is decided between those crossings. The margin is about eight
  times the 0.116 s by which A5's timing still differed on Mexico City, and it also keeps out most of the
  tow. The share of green car-laps this removes is reported per race.
- Straights and flat-out runs as in A2: full-throttle runs of 400 m or more on the race's reference lap,
  none across the Control Line; on each lap, the longest unbroken full-throttle, no-brake run inside the
  straight.
- Bins: 10 km/h wide, edges from 150 to 300 km/h. Below 150 km/h these cars are held back by grip and gear
  changes more than by power; above 300 km/h acceleration is small and set by energy-management choices
  that differ from car to car (clipping), which would read as faults. A bin's time is from the run first
  reaching its lower edge to first reaching its upper edge, by linear interpolation, valid only if both
  crossings are bracketed by samples of the run, no two samples between them are more than 60 m apart, and
  the speed is not stale (A2's rule).
- Cell: s = ln(the car's bin time / the median bin time of the other cars with a valid time in that bin, on
  that straight and lap, on clear laps), if there are at least five; positive means slower.
- x: the median of the car's cells on the lap, if it has at least three; a median, so one bad bin cannot
  move it.

Detector, per car and race:
- Reference: the median x over the car's first five laps with an x in the race; monitoring starts at the
  sixth. z = (x - reference) / sigma, capped at 4, where sigma is frozen from development by A2's rule (the
  median over healthy car-races of the standard deviation of x's lap-to-lap changes, divided by sqrt 2).
- S = max(0, S_previous + z - 0.5), so the CUSUM is tuned to a shift of one sigma; laps with no x are skipped
  and S carries over. Alarm when S > h; S is reset to 0 after an alarm. Alarms less than five laps apart are
  one episode.
- h: the smallest value on the grid 3.5, 4.0, ... 20 at which alarm episodes on healthy development
  car-races are at most 0.02 per car-race. From 3.5 up, no single lap can raise an alarm. If no value meets
  0.02, the design stops there and the next entry says so.
- Healthy: a classified finisher with no incident of any grade listed for that race, with at least ten laps
  with an x.
- Baseline, set and judged the same way and reported beside A3: the same CUSUM on lap time against the field
  (ln of the car's lap time over the median of the other clear cars on that lap). If it flags as many
  incidents as A3 at the same false-alarm rate, A3 adds nothing over lap times, and that is reported.

Development, on every 2026 race whose lap table loads (Australia does not): the code reports per race the
green and clear car-laps, coverage (car-laps with an x), sigma, the false-alarm rate at each h, the chosen h,
the baseline, and the x and S traces of the eight incident windows (bah-had, can-rus, mon-nor, bar-ant,
chn-ver, aut-str, sao-str, qat-alo). The bin edges, the five other cars, the three cells, the five reference
laps and the 1.0 s margin may be changed once, in one dated entry, only to raise coverage or to bring the
healthy false-alarm rate down; the incident traces are printed for the record and no value is chosen by
them. The same rules apply to the 2026 races, although Overtake there changed power only above
290 km/h, so that development coverage is what 2027 can expect.

Freeze, before the first 2027 race: one dated entry whose heading says "A3 values frozen" gives sigma, h,
the commit, and C1's share threshold, which is three quarters of the pooled development coverage, rounded
down to 5%. That commit is tagged a3-frozen and pushed, so anyone can check the date. The 2027 run refuses
to start without that entry and those values, as A2's did.

Labels for 2027, recorded for each race before A3 is run on it: within three days of the race, team and
power-unit maker race reports are searched first and the press after, for power-unit, ERS, battery,
energy-store, MGU-K or control-electronics problems in the race. Grades as in A2: A when the team or maker
attributes a retirement or a loss of power in the race to one of them, B when it is suspected or not
confirmed; running short of energy or planned energy management is not an incident. Each entry goes into
configs/pu_incidents_2027.yaml with its links and problem lap (A2's rule), and is committed; only then is
A3 run on that race and its output committed. The frozen code gives the same output whenever it runs, so
running it after the labels cannot change it, and labels written before the output is seen cannot be shaped
by it. The FIA parts counts are reported, not used as labels.

Checks, judged once after the last 2027 race over all loaded 2027 races; if one fails, no prediction is read
and this registration ends:
- V1: each car's last five green laps have no x at no more than twice the rate of its other green laps,
  pooled.
- C1: the share of green car-laps with an x is at least the frozen threshold, and at least half of the
  grade-A incidents whose car completed ten laps or more have a ready window (an x on a lap of the window,
  with at least five earlier laps with an x).

Registered predictions on the 2027 races:
- PH1: the right car alarms within the 3 laps up to and including the problem lap in at least half of the
  grade-A incidents with a ready window, with an exact binomial 95% interval. With fewer than four such
  incidents, PH1 has no verdict and the count is reported.
- PH2: alarm episodes on healthy car-races are at most 0.05 per car-race, pooled, about one per race with 22
  cars, with per-race counts and an exact Poisson interval. h is set at 0.02 on 2026, so this allows the rate
  to rise two and a half times on races the design has not seen.
Reported only: lead time (laps from first alarm to problem lap), grade-B and unmonitorable cars, the
lap-time baseline, the parts counts. Each race's labels and output are committed as the season goes, with no
verdict before its end; any change during the season is a dated amendment, and the frozen run is reported
beside it. One season holds perhaps eight incidents, mostly from a few makers; a pass would show that the
monitor works there, not that it works in general.

## 2026-12-15 (later): Power-unit health monitor, A3 code written, before it is run on any race

The A3 code is src/erslens/pu_bins.py and scripts/pu_health_a3.py, with tests on made-up tables
(tests/test_pu_bins.py, tests/test_pu_health_a3.py). No race has been read for it. Details the registration
left open, settled here before any output:
- Crossings: the first Control Line crossing of the race has no car ahead, so its gap counts as unlimited.
  Lap 1 starts from the grid, so it has no crossing; lap 2 is therefore clear only if Overtake was disabled
  from the start of lap 1 to the end of lap 2. Each car's last timed lap adds the crossing that ends it.
- Wet: a lap number is not green for any car if any car ran intermediate or wet tyres on that lap number.
- Low Grip Conditions: the wording of the race-control message is not known. A period starts at a message
  containing LOW GRIP and ends at the first later one that also contains END, NO LONGER, LIFTED, CANCEL or
  WITHDRAWN, or at the end of the race. Every such message is printed in development and kept in the
  output, so the rule can be checked against what race control wrote.
- Bins above the highest speed of a lap's run are skipped, as are bins A2's validity rule rejects.
- Lap time for the baseline: OpenF1 lap durations.
- Development uses the incidents of configs/pu_incidents_2026.yaml only to choose healthy car-races; it
  prints each incident's last ten laps (lap, x, S) for the record, which are not used to set anything.
- A 2027 race is refused, before any 2027 data is read, unless the log has the "A3 values frozen" entry,
  every frozen value is in configs/pu_health_2026.yaml, the race's labels are recorded as searched in
  configs/pu_incidents_2027.yaml, and every grade-A in-race incident there has a problem lap.

Next: run development on the 2026 races and record its output in a dated entry.

## 2026-12-16: Blind 2027 test of public energy estimators, registered before any code and any 2027 session

Why: at least eight public projects now estimate 2026 energy use from the speed trace (listed in the review
of 2026-12-16, kept outside the repository), and almost all check themselves only on their own simulators.
No two are scored on the same thing, so no one can say which, if any, is right. Blind prospective tests
settle this kind of question in other fields: CASP for protein structure (predictions of structures not
yet released, scored by independent assessors since 1994) and the prospective Soccer Prediction Challenge
(Machine Learning, Springer). This entry sets up the same design for the 2027 season, the first with a
300 kW MGU-K outside Overtake and 375 kW harvesting, so every model built on 2026 is judged out of sample.
The 2027 season protocol (2026-12-02) and A3 (2026-12-15) are unchanged; ERS-Lens enters the test like
anyone else.

Targets: what public data reveals after each race, measured by frozen code, per car:
- T1, clipped: the car clips if half or more of its clean laps have a full-throttle speed drop of 3 km/h
  or more on the longest flat-out straight (the season protocol's rule, applied to one car). Forecast as a
  probability.
- T2, drop: the median full-throttle speed drop in km/h over the car's clean laps on that straight.
  Forecast as a median and an 80% interval (10th and 90th percentiles).
- T3, top speed: the median top speed in km/h over the same laps. Forecast as a median and an 80% interval.
Measurement: the race-week judging path of the season protocol (OpenF1 race laps, track from the event's
qualifying with the seam bridged, longest flat-out straight, scripts/derate_analysis.analyse_driver for
clean laps). A car is scored if it has at least 10 clean laps; a race is scored if at least 10 cars are.
Not scored, and reported: wet races (intermediate or wet tyres used by any car on a third or more of the laps),
cancelled or red-flag-shortened races, and races whose OpenF1 data cannot be read within seven days.
The battery's state is not a target: no public source gives it for 2027. Only observable effects are
scored, and the write-up will say so.

Entries:
- A file per entrant and race, one row per car number: p_clip, drop_q10, drop_q50, drop_q90,
  top_q10, top_q50, top_q90, with q10 <= q50 <= q90. A missing car or target is filled with the baseline
  B0 for that entrant, so leaving out hard cases cannot help.
- On time means GitHub received it (the pull request's opening time, or the push time of the commit
  that adds it, as the GitHub API reports) before the race's scheduled start in the FIA timetable.
  Committer dates are not used, as anyone can set them. Late entries are published and not scored.
- An entrant who misses a race is scored with B0 for that race, so choosing races cannot help.
- Each entrant gives one line on the method. Code may stay private. Entries are published as received.
- Anyone may enter. Invitations are sent by the author, not by any automated account.

Baselines, entered by the author under the same deadline:
- B0, "same as 2026": for each car, its team's 2026 value at the same circuit. T1 is the share of the
  team's 2026 clean laps there that clipped; the T2 and T3 medians are the mean of the team's two car
  medians there. The 10th and 90th percentiles are that median plus the 10th and 90th percentiles of
  (car median minus its team's mean) over all scored 2026 car-races, so B0's intervals are as wide as
  teammates differ. At a circuit not raced in 2026, the team's median over all 2026 circuits; for a team
  new in 2027, the field's.
- B1, persistence: the car's own value at its previous scored 2027 race; B0 before the first.
- E1, ERS-Lens: the season protocol's calibrated forecast for T1 and T2 at race level, given to every car,
  and the 2027 model car's top speed on that straight for T3. E1's T3 interval comes from the 2026
  hindcast residuals of the same quantity, computed by the committed code before the first race.

Scoring, proper rules only:
- T1: Brier score.
- T2 and T3: interval score of Gneiting and Raftery (2007) for the 80% interval plus absolute error of the
  median, combined as the weighted interval score of Bracher et al. (2021, PLoS Computational Biology).
- Per race, an entrant's score on a target is the mean over scored cars. Skill = 1 - score / score of B0.
- Season table: mean skill over scored races, per target. Uncertainty from a bootstrap over races.

Registered questions, judged once after the last 2027 race over all scored races (N):
- BT1: E1 beats B0 on T1 (lower mean Brier score), by a one-sided Diebold-Mariano test on per-race score
  differences at the 0.05 level (Diebold and Mariano 1995, with the small-sample correction of Harvey,
  Leybourne and Newbold 1997).
- BT2: E1 beats B0 on T2, same test.
- BT3: E1 beats B0 on T3, same test.
- BT4: B1 beats B0 on T1, same test. Whether last race says more than last year is a finding in itself.
If N is below 10, nothing is declared held or not held, and the numbers are reported. Other entrants are
compared with B0 the same way, reported but not registered, since their entries are not known now.

Before the first 2027 race: the scoring and measurement code is committed with tests, run once as a dry
run on the last four 2026 races with B0 built from the 2026 races before them (testing the pipeline only;
those results decide nothing), and tagged blind-2027-v1 by the author. All 2026 OpenF1 responses the
measurement and B0 rely on are archived with checksums, because F1's timing archive has refused
requests without an F1 TV token since about 15 October 2026 (FastF1 issue 978) and ERS-Lens depends on
OpenF1 alone.
A3 runs on the same races and its alarms are reported beside the table. It is not scored here.

## 2026-12-16 (later): Power-unit health monitor, A3 development run 1: no alarm level meets the target, a tyre bug found, and what follows

The development run was made once on commit b0cc8bd (A3 code as in 9c27ea6). Its output, in full in the
author's terminal and in results/pu_health_a3/development/summary.json:

| Item | Result |
|---|---|
| Races loaded | 22 (Australia not loaded, as in A2) |
| Green car-laps with an x | 4,978 of 17,730 (28%); C1's share for 2027 would be 0.20 |
| Races with no x | Canada, Bahrain, Hungary, Japan, Dutch, São Paulo; Las Vegas 2% |
| Noise scale sigma | 0.04996, from 206 healthy car-races |
| h | none on the grid 3.5 to 20 meets 0.02 alarm episodes per healthy car-race |
| Lap-time baseline | sigma 0.00519, no h either |
| V1 | 0.711 of 1,927 late green laps without x, 0.776 of 19,746 others: pass |
| Incident windows | none of the eight ready (printed for the record only) |

Checked against sources before anything else:
- Low Grip. Bahrain, Dutch and São Paulo have no green lap because race control declared Low Grip
  Conditions before the start and never ended them. That is the rule working: under Sporting Regulations
  B1.5.12 (Issue 6, 28 April 2026) Normal Grip Conditions may only be declared during qualifying, so a
  declaration on race day holds for the whole race, and in Low Grip Conditions maximum ERS deployment is
  reduced (FIA, refinements to the 2026 regulations, April 2026). These races are rightly not green.
- Canada. The run calls laps 1 to 66 wet. The race reports say the track was dry at the start and every
  car that started on intermediates was on slicks by lap 5 (PlanetF1, Canadian GP race report). The cause
  is in openf1.driver_race: it took the first stint whose range held the lap, and a stint with an empty
  lap_end held every later lap. That is a bug, not a design question: the registration says a lap is not
  green when a car is on intermediate or wet tyres during it, and the code did not do that. Fixed with
  openf1.stint_compound (the latest-starting stint that covers the lap; an open stint ends where the next
  starts), with tests. This changes no registered value. Run 1 is kept on record and superseded.
- Japan and Hungary have clear laps but no x, and Las Vegas has almost none. Not explained yet. The V1
  counts (21,673 rows) do not match the 17,730 green car-laps either. Both are read from the exploratory
  script below before the corrected run is recorded.

Why no h can be found, as far as can be said without more output. Even independent noise cannot meet
0.02 at h 20 or below when a car-race has many values, because the reference, a median of five values,
has its own error (about 0.54 sigma) and that error stays in every later z of a CUSUM tuned to one sigma.
A simulation with independent standard normal values, 4,000 car-races each, the registered k, cap and
episode rule: with 25 values per car-race, 0.03 at h 12 and 0.003 at h 20; with 40 values, 0.033 at h 20.
This should have been checked when A3 was registered and was not. The 2026 data fail even at h 20, so
something more is likely: each car's acceleration against the field wandering within a race (energy
management, tyres). scripts/pu_health_a3_explore.py measures both: lag-1 autocorrelation, sd(x) over the
noise scale, the mean shift after the reference, false-alarm rates for 5 to 15 reference laps, and the
same with each car-race's values shuffled, which keeps reference error and removes wandering. It also
prints, per race, clear cars per lap, bin times per straight, cells and the stints that made laps wet.

Fixed now, before the corrected run or any exploratory output is read:
1. The corrected development run is the one that counts. If some h on the grid meets 0.02, A3 goes on as
   registered.
2. If none does, the registration's one allowed change is used, and only on the number of reference laps:
   the smallest of 6, 7, ... 15 at which some h on the grid meets 0.02 on healthy car-races. The baseline
   takes the same number and reports its own h, or none. C1's "at least five earlier laps with an x"
   becomes the same number, since monitoring cannot start before the reference is complete. sigma, k, the
   cap, the grid and the target do not change. The incident traces are not used.
3. If no number from 6 to 15 meets it, A3 stops, and the next entry says so with the exploratory
   measurements beside it.
4. The exploratory output decides nothing beyond rule 2. It is recorded either way.

## 2026-12-20: ERS-Lens Gauge, pilot G0 registered before any broadcast reading is taken

Why: the world feed showed some cars' battery state of charge in early 2026 races and then mostly
stopped. Those on-screen values are the only public readings of the quantity finding 1 says speed
alone cannot recover. The gauge is a state-space estimate of each car's charge through a race from
public data (the FIA limits in configs/, the finding-2 power drop, throttle and braking, Overtake
periods), with credible bands that widen where the data cannot pin charge down. This pilot asks
only whether it tracks the broadcast readings on one race before more work goes into it.

Readings (transcribed by hand from Formula 1's own free highlights and clips of the 2026 Australian
Grand Prix race; only numbers and timestamps are recorded, no frames are stored or published): one
row per car per on-screen reading, with driver code, lap from the timing tower, location as the
nearest named stretch or corner, value as shown (percent, or a bar read to the nearest 5%), source
link, video time and clarity (clear or partial). Format and checks: scripts/gauge_readings.py.

Blinding: the readings file stays in data/gauge/ (not in git). Only its SHA-256 and the counts
printed by `gauge_readings.py check` are committed. The gauge code, its settings and the table that
turns each named location into lap distance (midpoint of the stretch on the qualifying reference
lap) are frozen in a commit before the file enters the repository or is shared with anyone
building the model. Nothing about the model is tuned on these readings, before or after.

G0, data gate: at least 15 clear readings with driver and lap, from at least 4 drivers. If Australia
has fewer, readings are added in this fixed order before any modelling: China, Japan, Hungary. If
the four races together still fall short, the pilot stops and the gauge is reported as not
checkable against broadcast readings.

G1, primary test, judged once on the frozen code: Spearman rank correlation between the gauge's
posterior median at each clear reading (that car, that lap, that lap distance) and the displayed
value. G1 holds only if the correlation is at least 0.5 and beats both car-blind baselines by at
least 0.1:
- B1: the optimal solver's within-lap charge profile for the race under its 2026 race rules (the
  scripts/race_plan.py lap table, low car), read at the same lap distance; the same for every car.
- B2: distance since the end of the previous full-throttle straight on the qualifying reference
  lap, the same for every car.
A permutation p-value for the gauge's correlation is reported beside it. Spearman is used because
the broadcast scale (percent of what) is not published, so only order is compared.

Reported, not judged: coverage of the 80% bands after a linear map from the model's energy to the
displayed scale, fitted leave-one-out over the readings.

If G1 fails, the gauge is reported as not validated on these races, with the readings and the
frozen code published as they are; any further attempt is a new registration made after this
result.

## 2026-12-20 (later): ERS-Lens Gauge, amendment GA1 and the model's design D1, before any reading and any code

GA1, when the broadcast is read. The 2026-12-20 entry had the readings transcribed by hand before the
gauge was built. Instead they are transcribed after it is frozen, from screen captures of the videos,
so the model stays blind:
1. D1 below is coded, tested, and frozen in a commit tagged gauge-g0-frozen before any reading is taken
   by anyone.
2. Readings are then transcribed from Formula 1's own free videos (formula1.com and the Formula 1 YouTube
   channel), with the same columns, numbers only, no frames kept. A reading that cannot be read clearly
   from a capture is read by Priyanshi Sharma from the playing video and marked "by hand" in note; one
   that cannot be read either way is left out.
3. The G0 data gate is counted, the file's SHA-256 is committed, and Priyanshi Sharma re-reads five rows
   chosen by the first eight hex digits of that SHA-256 as a seed (numpy default_rng, rows drawn without
   replacement among clear rows) against the videos. Any row she reads differently is corrected and
   reported before the frozen code is run once.
Everything else in the 2026-12-20 entry stands: G0, G1, B1, B2, the reported coverage, and the rule that
nothing is tuned on the readings.

D1, the model. Finding 1 says one car's battery energy cannot be read from one straight: an unknown
function of speed (engine power against drag) absorbs it. That function belongs to the car, not the lap,
so it cancels when the same car's laps are compared with each other. D1 uses only that lap-to-lap
variation, and lets the lap-time-optimal solver say how a car's straights change with its charge.

- Latent state: the car's charge at the start of each racing lap, on the race_plan grid of nine levels
  (0, 0.5, ..., 4 MJ). A hidden Markov model over laps, so inference is exact (forward-backward), with
  no sampling noise. A Kalman filter is not used because the state is bounded and the solver's
  response to it saturates; a particle filter is not needed on a nine-state grid.
- Transition, fixed now: stay 0.6, one level up or down 0.2 each, folded back at the ends. First racing
  lap: uniform over the nine levels.
- What each level predicts: one solve_refined per level for the race under its 2026 race rules
  (scripts/race_plan.py settings, low car, start level = end level), giving a speed trace and a charge
  trace over the lap. On each straight of the qualifying reference lap found by
  erslens.overtake.straights (98% throttle, at least 400 m), two features: top speed, and the
  full-throttle speed drop from that top to the straight's end.
- Emission: the car's real feature on straight k, lap l, is the level's feature plus a constant for
  that car and straight plus Gaussian noise. The constants (one per car and straight) and the noise
  scale (one per straight and feature, shared by all cars) are fitted by EM with the HMM. The constants
  are why absolute charge across cars is not claimed: any common shift goes into them, and the
  write-up says so.
- Laps not used for emission (state still carried through them): laps 1 and pit in/out laps, Safety
  Car and VSC laps, laps with any car's intermediate or wet tyres, laps in which the car had Overtake
  enabled (erslens.overtake), and a straight on which the car was within 1.0 s of the car ahead at the
  straight's start (tow), from OpenF1 intervals.
- Charge at a reading: the posterior over the lap's start level is mixed through that level's charge
  trace at the reading's lap distance, plus a straight line from the start level to the next lap's
  start level over the lap, so the lap's net change is carried. The posterior median is G1's estimate;
  the 10th and 90th percentiles give the 80% band.
- Lap distance of a reading: the midpoint of the named stretch on the qualifying reference lap, from a
  table written with the code and frozen with it.

What is expected, said now so it can be checked: the bands may come out nearly as wide as the window.
If the solver's features barely change with charge on Albert Park's straights, the posterior stays
near uniform and G1 will likely fail. That is a finding about what public data can show, and will be
reported as such.

## 2026-12-20 (later): ERS-Lens Gauge, amendment D1a, from synthetic tests of the D1 code, before any race data or reading

Written with the code (src/erslens/gauge.py, scripts/gauge.py), before the code has read any race, and
before any reading exists. Each change comes from writing or testing the code on made-up data.

1. Offsets and charge trade off per car. Where the solver's features change evenly with charge, a car's
   laps can all move up a level while its offset moves down, and the fit is nearly as good. EM settles
   on one such shift, so its bands would be narrower than the data allow; on made-up data with an even
   response, two of four cars came out at the wrong shift with confident posteriors. Instead: one EM over
   all cars gives the noise per straight; then each car's EM is restarted from each of the nine shifts
   with that noise fixed, and the distinct solutions are mixed by likelihood. On made-up data this keeps
   lap-to-lap changes (over 80% of laps right relative to each other) and widens the bands where absolute
   charge is not identifiable; where the response bends (more charge stops helping), cars whose laps
   cross the bend are placed (over 60% of laps exactly right) and cars that stay on one side are not.
2. A lap's level is its charge at the solver lap's start, the slowest point of the lap (where
   optimal.solve_refined starts), not the Control Line. A reading before that point belongs to the
   previous solver lap; a reading before the race's first slowest point uses lap 1's level only.
3. Straights come from the qualifying reference lap (openf1.reference_lap); a straight that crosses the
   Control Line keeps only its part after the line, since race laps are cut there. Solver laps use the
   same windows scaled by the ratio of lap lengths. A straight or feature the solver cannot read at some
   level is dropped for all cars.
4. Tow: the car's OpenF1 interval to the car ahead at the time it reaches the straight's start, from the
   nearest sample within 5 s. No sample that close: the straight is dropped. A lapped car ("+1 LAP")
   counts as far.
5. Overtake: during an enabled period (erslens.overtake), a car within the Detection Gap plus 0.25 s of
   the car ahead when it crosses the Detection Line, or with no interval sample within 5 s, is treated
   as enabled; that lap and the next are not used for emission (the Overtake activated before the Control
   Line runs into the next lap). The 0.25 s covers the line-timing noise of about 0.1 s found on
   2026-12-08/09. Australia's Detection Line is the value in configs/overtake_2026.yaml, which the FIA
   document marks TBC; an error there only moves which laps are dropped.
6. Locations: a reading's location is a corner ("T5"), a stretch from one corner forward to another
   ("T5-T6", its midpoint), or "main straight" (from the last corner to the first across the Control
   Line, its midpoint). Corner distances are the corner markers of the MultiViewer circuit data that
   FastF1 uses, each placed at the nearest point of the qualifying reference lap's OpenF1 position trace,
   the way FastF1's add_marker_distance does. They are written to configs/gauge_corners_2026.yaml by
   `scripts/gauge.py corners` and frozen with the code. scripts/gauge_readings.py now refuses any other
   location text.
7. An undefined Spearman correlation (all values on one side equal, as B1 and B2 are for readings at
   the same place) counts as 0.
8. `scripts/gauge.py score` refuses to run unless the tag gauge-g0-frozen exists, the Gauge code and
   corner table are unchanged since it, and the readings file's SHA-256 is in this log.

## 2026-12-20 (later): ERS-Lens Gauge, amendment GA2: Australia replaced by the next race in the G0 order, before any reading

Running `scripts/gauge.py features` stopped at Australia's lap table: OpenF1 holds 45 of the 1,003 laps
Jolpica times. This was already known (not loaded since the probe of 2026-10-30; a2.not_loaded in
configs/pu_health_2026.yaml) and should have been checked before the 2026-12-20 entry named Australia.
No reading of any race has been taken, so the change cannot be steered by the readings:
- Australia is dropped. The G0 order becomes China, then Japan, then the Hungarian Grand Prix; the gate
  (at least 15 clear readings from at least 4 drivers) counts all readings taken so far, and races are
  added in that order only while it is not met.
- Readings go to one file, data/gauge/readings_2026.csv, with the race in its race column;
  scripts/gauge_readings.py refuses any other race. G1 pools every clear reading in the file.
- Everything else in the 2026-12-20 entries, GA1 and D1a stands.

## 2026-12-20 (later): ERS-Lens Gauge, amendment D1b: one speed-only feature definition for solver and real laps, before any fit or reading

What was run: the nine solver laps for China, Japan and Hungary (Kaggle T4 GPUs; every solve passed its
checks, optimality gaps at most 0.002 s), and `gauge.py features` on the three races with a count of why
each straight of each usable lap was or was not read. No fit has been run and no reading exists.

What it showed. D1 read real laps with scripts/derate_analysis.lap_quality, which was built for straights
that end in hard braking and wants an unbroken full-throttle run. Most 2026 race straights fail it:
straight-laps read were 562 of 1,816 in China, 287 of 1,263 in Japan and 14 of 1,760 in Hungary, the
rejections mostly "no_braking_decel", "no_flat_out" and "data_ends_before_braking". Those are not data
faults: a race straight that ends in a lift, or is driven with lift-and-coast, is exactly the energy
management the gauge is meant to see. The solver side had a related fault: its full-throttle mask (no
harvest but super-clipping, no coasting) counts braking as full throttle when the harvest limit stops
braking harvest, which gave China's last straight a 229 km/h "drop" at the 0 MJ level.

The change, D1b: both sides use one kinematic reading of each straight window (the reference lap's
full-throttle run, as before): the top speed in the window, and the speed at the window's end point
(erslens.gauge.window_features). No throttle, brake or harvest classification is involved, so a lift,
a super-clip or an early brake all show in the end speed. A real window is refused only for data faults,
with scripts/derate_analysis's limits: fewer than 5 samples, a gap over 60 m inside the window or at
either edge, or 10 equal speeds in a row. On the solver laps, the end speed does not change with charge on
some straights (where the solver is already braking at the reference lift point); the fit then learns a
wide noise there and those straights inform little, which is the honest outcome. Nothing else in D1, D1a,
GA1 or GA2 changes.

Known and not changed: fuel burn and tyre wear move speeds over a race and are not modelled; a trend of
either kind can be read as a change of charge. China's race has no telemetry for ALB, BOR, NOR and PIA;
a reading of those cars would get the prior only.

## 2026-12-20 (later): ERS-Lens Gauge, amendment D1c: fuel burn taken from the solver, before any fit or reading

Why: D1b left fuel burn unmodelled. A car is about 70 kg lighter at the flag than at the start, which
raises speeds on the straights steadily through a race, and a steady rise is what a slow fall in charge
looks like to the model, so leaving it out biases every lap's reading by its position in the race.

What was tried first and dropped: a straight-line trend in lap number in each car's offset, fitted by EM.
On the synthetic tests it failed (recovery of the planted levels fell from passing to 0.24 and 0.29, and
the dropped-straight offset test failed): a trend in the offset and a slow drift of charge explain the
same data, so a free trend takes away the very signal the gauge reads. A trend must come from outside the
speed data.

The change, D1c: the solver laps are run at three fuel loads, full (70 kg), half (35 kg, the D1 laps) and
empty, at each of the nine charge levels (27 solves per race). Lap l of n (l from 0) is taken to carry
70 kg x (1 - l/n), burnt at a constant rate to empty at the flag, and its level features are read
piecewise linearly between the three loads (erslens.gauge.fuel_features). The offset stays one constant
per car, straight and feature, as in D1. Each load's laps are unrolled with that load's own lap start.
`gauge.py fit` refuses unless every solve at every load passed its checks, and prints the median change of
a feature from full to empty. The synthetic test planted a 12 km/h full-to-empty effect: with it modelled
the planted levels were recovered on two-thirds of laps of both cars whose charge crossed the middle
level; with it left out, recovery on those cars fell to 0.0 and 0.27.

Known and not changed: tyre wear, track evolution and wind are not modelled. Pit stops do not add fuel in
2026, so the constant burn is broken only by safety-car and VSC laps, which burn less; those laps are
already out of the fit (D1), but they shift the fuel of every later lap a little. Nothing else in D1, D1a,
D1b, GA1 or GA2 changes.

## 2026-12-20 (later): ERS-Lens Gauge, amendment D1d: stale speed told apart from a car holding its speed, before any fit or reading

Why: D1b refused a straight with 10 equal speeds in a row anywhere in it. scripts/derate_analysis, where
that limit came from, says repeats near the top speed are genuine, and a car that super-clips or meets
its drag limit does hold its speed; refusing those straights would drop exactly the laps that show the
battery running out. In Hungary the rule refused 681 straight-laps.

What was looked at: `gauge.py frozen` listed every run of 10 or more equal speeds on a refused straight,
with the other channels over it. China: 228 runs, 130 within 2 km/h of the straight's top speed, 78 with
rpm unchanged too. Japan: 108 runs, 68 near the top, 26 with rpm unchanged. Hungary: 790 runs, median
37 km/h below the top speed, 157 near the top, 72 with rpm unchanged. No speed, fit or reading was used
to choose the rule below; its limits are derate_analysis's, set on 2026 data before the Gauge existed.

The change, D1d, for real laps only (solver laps have no stale data and are not checked):
- 4 equal speeds in a row more than 15 km/h below the straight's top speed refuse it as "stale_speed":
  there the car is speeding up or slowing down, so a held value is a channel that stopped updating
  (derate_analysis STALE_RUN and STALE_MARGIN_KMH);
- 10 equal samples in a row with rpm unchanged too refuse it as "frozen_record", a repeated record
  (derate_analysis FROZEN_ANYWHERE_RUN);
- equal speeds within 15 km/h of the top speed with rpm changing are a car holding its speed, and kept.
The rpm check cannot catch a stale speed near the top speed while rpm still updates; such a sample can
move the end-speed feature by its distance from the true speed, which the fitted noise then carries.
Nothing else in D1, D1a, D1b, D1c, GA1 or GA2 changes.

## 2026-12-20 (later): ERS-Lens Gauge, amendment D1e: the official timing speeds as a second measurement, before any fit or reading

Why: under D1d Hungary keeps 175 straight-laps of 1,760 (about 8 per car); its car speed channel holds
values for seconds where the car must be speeding up (759 of 880 usable laps refused on the first straight).
Japan and China keep 934 and 1,177. A gauge for Hungary built on that channel alone would be the prior.

What exists: OpenF1's laps table carries three speeds from the official timing system for every lap of
every car: i1_speed and i2_speed (the two intermediate points) and st_speed (the speed trap). They come
from the timing loops, not from the car's data channel, so the stale speed does not reach them. The
repository read st_speed once before (2026-12-02, qualifying only, team speeds against clipping); it has
not been used for laps or charge. OpenF1's documentation does not say where the points are.

The change, D1e:
- Each point's distance on the lap is estimated in `gauge.py features` from that race's own clean laps
  (the laps the fit may use): the 5 m grid distance at which the laps' integrated-distance speed traces
  differ least from the timing value, by the median absolute difference over laps
  (erslens.gauge.locate_point). A point is used only if that median is at most 3 km/h, a limit set now,
  before any location is seen, and if at least 20 clean laps carry a value.
- A used point adds one feature per lap: the timing speed, compared with the solver lap's speed at the
  same distance (scaled to the solver track's length as the straights are), with its own per-car offset
  and noise as every feature has. The tow rule applies at the moment the car passes the point.
- Laps excluded for any reason in D1 (lap 1, pit, SC/VSC/red, wet, Overtake) stay excluded. Cars with no
  car data stay out (China: ALB, BOR, NOR, PIA), because the Overtake and tow rules need their position.
Known: a point in a corner is read where the solver's speed hardly changes with charge; the fit then
learns that it says little. The two sources measure speed differently, which the per-car offset holds
as long as the difference does not drift. Nothing else in D1 to D1d, GA1 or GA2 changes.

## 2026-12-20 (later): Japan's reference lap is 7% short; every model result at Japan used a wrong track

Found while checking the Gauge's data (`gauge.py carcheck`, patch 0149): Japan's race laps integrate to
1.07 times the length of its qualifying reference lap; in China and Hungary the ratio is 1.00.

Checked against official values:
- Every saved track against the FIA centreline length of its circuit (configs/overtake_2026.yaml, read
  from the FIA Power Unit Information documents), new scripts/check_tracks.py: 19 tracks lie at 0.980 to
  1.015 of the centreline; Japan's (results/tracks/Japan.npz, commit beb08d8, 2026-11-01) is 5,385 m
  against 5,807 m, 0.927.
- The solver's Japan laps take 79.3 to 81.5 s (Gauge levels, 2026-12-20); the official pole was 1:28.778
  (FIA qualifying classification, Suzuka, 28 March 2026). A track missing about 7% of the lap's distance
  with its speeds right gives a lap about that much too fast, which is what the solver shows.
- The Gauge's OpenF1 reference lap for Japan is also short (5,380 m), so the fault is in that lap's
  car data in both sources, not in one loader.
The bounds 0.975 and 1.02 were set after seeing these ratios; Japan lies far outside any bound that
keeps the other 19.

The change: a reference lap is now the fastest valid lap whose integrated length is within 1% of the
median length of the five fastest drivers' best laps (erslens.openf1.reference_choice). Every study that
reads openf1.reference_lap uses it from this commit on: the Gauge, the Overtake audit and the health
monitor (A2, A3). scripts/export_tracks.py gains --replace to rebuild one track; Japan's is rebuilt with
OpenF1 data on the author's machine, so it no longer comes from the same source as the other tracks
(FastF1, 2026-11-01).

What the wrong track touched, all left as recorded (no verdict is changed after the fact):
- every model result at Japan since 2026-11-01: the Strategy Lab hindcast rows, the 2027 forecast and
  the race-week checks that include Japan. The hindcast's Japan misses (real drop 46 km/h against 20.6,
  and "far above its range") may be partly this error; that is a question for the re-run, not a finding.
- the health monitor's "Japan has clear laps but no x" (A2/A3, not explained yet) used Japan's short
  reference for its bands.
- the Gauge: Japan's corners, straights, timing-point scaling and solver levels must be rebuilt.
To do, each reported as a correction beside the original: re-run Japan's rows of the hindcast and of
the forecast on the rebuilt track; re-run A3's development run with the checked reference.

## 2026-12-21: ERS-Lens Gauge, amendment D1f: a lap's car data places it only if its length is right; timing points located in qualifying, before any fit or reading

What was seen (`gauge.py carcheck` and `trace`, patches 0149 and 0151): in Hungary the car speed channel
repeats 78% of samples (about 50% in China and Japan), and six clean laps of one driver integrate to
4,115 to 4,961 m against a reference of 4,341 m, with top speeds 271 to 323 km/h where the speed trap
read 314 to 325 km/h. The channel holds values long enough that the summed distance and the peaks are
wrong. Six China laps integrate to 5,373 to 5,417 m against 5,406 m. Every position on a Hungarian lap
taken from its car data (a straight, the Detection Line, a timing point, a tow check) is therefore off by
up to hundreds of metres, which is why D1e could not locate Hungary's timing points from race laps.

The change, D1f (all races):
- A race lap's car data places it only if it integrates to within 2% of the reference lap's length.
  The 2% was set after seeing the lengths above; China's laps lie within 0.6%, Hungary's spread to 14%.
  A lap that fails is still a lap: it keeps its exclusions and its timing-point readings, but gives no
  straight features ("bad_distance").
- For such a lap, the moment it passes a distance (the Detection Line for the Overtake rule, a timing
  point for the tow rule) is its official lap start plus the reference lap's share of its own time at
  that distance, times the lap's official duration (erslens.gauge.seconds_into). Placed laps keep D1a.
- The timing points (D1e) are located from the qualifying session's valid laps whose car data passes the
  same length check, for every race, instead of from race laps: qualifying laps are driven alone and flat
  out, and the reference lap and the straights already come from them. The 3 km/h limit and the 20-lap
  minimum stay. Under D1e, from race laps, China's points were at 1,335, 2,910 and 4,470 m and Japan's at
  2,090, 4,635 and 5,060 m; the qualifying locations are reported beside them as a check.
Nothing else in D1 to D1e, GA1 or GA2 changes.

## 2026-12-21 (later): ERS-Lens Gauge, amendment D1g: how much the fuel correction matters, measured by a second fit, before any reading

What was seen: the solver laps (Kaggle, 81 solves, every one passed its checks) put full fuel against
empty at 0.47 s a lap in Hungary, 0.66 s in Japan and 0.76 s in China, about 0.07 to 0.11 s per 10 kg.
Published rules of thumb are larger: about 0.3 to 0.4 s per 10 kg (for one, a Prost team simulation of
Catalunya in 2001 gave 0.32 s, as quoted in a forum). The reason is in the solver: its corner speeds are
fixed from the reference lap (Track.v_limit_ms) and its braking does not depend on mass
(physics.brake_decel), so mass acts only through acceleration on the straights. The Gauge reads straight
speeds, so much of the lap-time gap does not reach it, but a heavier car also leaves corners slower, so
D1c may correct too little.

A check that does not work, tried and dropped: a residual trend over the race. On made-up data with a
drift the model did not carry, the fitted charge absorbed the drift and the residual trend stayed near
zero; a drift shared by all cars is exactly what a falling battery looks like. Only the readings, or a
fuel effect fixed from outside, can tell them apart.

The change, D1g: `gauge.py fit --fuel-scale 3` fits again with the solver's fuel effect tripled (the
ratio of the rules of thumb to the solver's lap-time effect, a probe of the size, not an estimate), writes
its files under a _fuel3x name, and reports against the primary fit the median change in each lap's
median charge and the mean change in the first and last thirds of the race. The primary fit (scale 1,
D1c) is the only one scored for G1; the scale-3 fit is reported beside it, so the reader sees how far the
pilot's answer leans on the fuel correction. Nothing else in D1 to D1f, GA1 or GA2 changes.

## 2026-12-21 (later): ERS-Lens Gauge, first fits, and amendment D1h: what the fit can recover, measured before any reading

The fits ran for the three races (D1 to D1g, fuel scale 1 and 3). What they show, without any broadcast
reading:
- Each car fits about as well under several charge shifts: 6 to 9 distinct solutions for most cars in
  China and Japan, 3 to 8 in Hungary. The mean largest posterior probability of a lap's level is 0.36
  (China), 0.49 (Japan) and 0.30 (Hungary), against 0.11 for knowing nothing.
- The solver laps explain why. Each lap is charge-neutral (optimal.py: the battery must end the lap at
  least as charged as it started), so a lap's speeds depend on its charge only where the battery reaches
  empty or full during it. Hungary's speed trap reads 316.4 km/h at every level from 0 to 3 MJ and its
  second timing point the same at all nine; China's speed trap falls from 311.7 km/h at 0 MJ to 270.2
  km/h at 4 MJ. The data can place a lap's charge where these bounds bite, and much less in between.
- With the solver's fuel effect tripled (D1g), the median charge of a lap moves by a median of 1.0 MJ in
  China (0.64 MJ higher on average in the first third of the race), 0.5 MJ in Japan and 0.0 in Hungary.
  China's answer leans on the fuel correction.
The model is not changed for this. Shrinking each car's offsets toward one value would narrow the
posteriors, but by an assumption about cars that nothing here tests, and it is not adopted.

The change, D1h: `gauge.py power` measures, for each race, how well the fit recovers charge it did not
see. Cars get charge paths drawn from the model's own transition matrix, readings from the race's own
solver features (fuel scale 1) with a car offset (sd 5 km/h) and the race's fitted noise, only where the
race had a reading; the fit is scored against the truth over every car-lap: Spearman between posterior
median and true charge, pooled over cars as G1 pools readings; the share of true levels inside the
10-90% band; and that band's median width. Five replicates, seed 0. It is an upper bound (real charge
does not follow the transition matrix and real noise is not Gaussian), and it is reported with the
G1 result. If its Spearman is below G1's 0.5 bar, the pilot is underpowered and is reported as such,
whatever the readings later show. Nothing else in D1 to D1g, GA1 or GA2 changes.

## 2026-12-21 (later): ERS-Lens Gauge, power results (D1h) and amendment GA3: the freeze pins the scored files

D1h, five replicates per race, seed 0, the race's own solver features, fitted noise and pattern of
readings; no broadcast reading used:

| race | Spearman, mean (min to max) | 10-90% band covers the truth | band's median width |
|---|---|---|---|
| China | 0.87 (0.82 to 0.91) | 0.95 | 1.0 MJ |
| Japan | 0.85 (0.83 to 0.86) | 0.96 | 1.0 MJ |
| Hungarian Grand Prix | 0.78 (0.69 to 0.87) | 0.94 | 1.8 MJ |

Every race is above G1's 0.5 bar, so a failed G1 would not be explained by too little data, as far as
this upper bound goes. The bands hold the truth more often than 80% (0.94 to 0.96): they are wider than
they need to be under the model's own assumptions, which errs on the honest side; the LOO coverage
reported with G1 measures them against the readings. Hungary's bands are nearly twice as wide, as its
timing points barely change with charge below 3 MJ.

GA3: the score reads, for each race, the saved solver levels, features and posterior (reading_rows),
and these depend on code outside the frozen files (openf1, overtake, pu_health, ingest, optimal, the
track files) and on OpenF1's data. So the freeze pins the files themselves: `gauge.py record` appends a
dated entry with the SHA-256 of the nine files and of the corner table, which is committed with them and
tagged gauge-g0-frozen. The score refuses if any of the nine files' SHA-256 is not in this log, as well as
on the earlier conditions (tag, unchanged Gauge code and corner table, readings file's SHA-256 logged).
Later work on the other modules therefore cannot change the Gauge's answer. Nothing else changes.

## 2026-12-21: ERS-Lens Gauge frozen (tag gauge-g0-frozen)

The files the G1 score reads, by SHA-256 (amendment GA3). The score refuses if any differs, if the
Gauge code or corner table differs from the tag, or if the readings file's SHA-256 is not in this log.
No broadcast reading had been transcribed when this entry was written.

- results/gauge/china_levels.npz: b4bd699470f1839e285ac8dfe3da1ff84df013782cb92a2314d4f590fa3dafeb
- results/gauge/china_features.npz: fb7d601ac0912ef9a829e45555fc2d6de21f0dd1bd29b599b77d38edcc420fb9
- results/gauge/china_posterior.npz: 4f773895cf4eabf52d98c6b8e54e06aae5a155510528463ed4e994834139df28
- results/gauge/japan_levels.npz: ba77573bd5d8907390fa6a1eb5eb2ef262b507cdada06ec0ba5ad15245794922
- results/gauge/japan_features.npz: e7ea812c8718e6c7c8a5054c947896d521f9ab3d98bba28b72e83a61a9a91f77
- results/gauge/japan_posterior.npz: 7efccc72ac9c91fb31033a9802883259c5f034123155005edff5da86adaffd7a
- results/gauge/hungarian_grand_prix_levels.npz: dcd2f1afc3b4a45e72479d9ddf0cff04df9483b6d607d9e7add3aad535150abe
- results/gauge/hungarian_grand_prix_features.npz: e6c2d79ec13d846e572563a45067ec3499c29892019b3727ef6302a993ca579e
- results/gauge/hungarian_grand_prix_posterior.npz: c84b80299c7db83c48fc3e9989d607ae52d25c3dc24193b43b72ceaf49cde901
- configs/gauge_corners_2026.yaml: 319b57d1bbe15323399d73a50f8debf5ce874473363f548e057f43dc5bdaf0a2

## 2026-12-22: ERS-Lens Gauge, secondary tests S1 and S2, registered before any broadcast reading

The Gauge is frozen (tag gauge-g0-frozen) and no broadcast reading has been transcribed. G1 stays the only
primary test and is not changed. Two secondary tests are added, computed by scripts/gauge_secondary.py from
what `gauge.py score` writes (readings_scored.csv and g1.json), so they cannot change G1's result:

- **S1, the bands mean something.** Over the clear readings, the Spearman correlation between the width of
  the Gauge's 10-90% band at a reading and its error is positive, with a one-sided permutation p below
  0.05 (widths shuffled, 10,000 permutations, seed 0).
- **S2, the Gauge is right where physics says it can be.** A charge-neutral solver lap changes with charge
  only where the battery reaches empty or full (first fits, 2026-12-21). So readings the broadcast shows at
  or below 25% or at or above 75% have a smaller mean error than readings between, by a one-sided
  permutation p below 0.05 (the near-an-end label shuffled, 10,000 permutations, seed 0). If either group is
  empty, S2 is reported as not testable.

Error is rank-based, as the broadcast shows percent and the Gauge megajoules: the absolute difference
between a reading's percentile rank among the Gauge's medians and among the displayed values. Both
tests are reported whatever G1 shows, and whatever they show.

A note on a frozen file: scripts/gauge_readings.py still says the readings file stays ignored by git. Since
2026-12-22 (.gitignore) data/gauge/ is tracked so the readings can be published; the file is not edited,
because it is part of the freeze.

## 2026-12-22 (later): ERS-Lens Gauge, G0 not met: the pilot stops

The readings were transcribed after the freeze (tag gauge-g0-frozen), from Formula 1's own free videos as
amendment GA1 requires, in the G0 order China, Japan, Hungary (amendment GA2). What the race videos show:

- **China.** The race highlights (youtube.com/watch?v=t8HpVlineX4) show each car's battery percent in two
  battles: lap 15, Colapinto and Hamilton, 7 readings each (3:11-3:17); lap 27, Leclerc and Hamilton, 15
  readings each (4:26-4:53). A second pass every 3 s over the whole video found no other battery graphic.
- **Japan.** The race highlights (oAtYfF0_4-I), checked every 3 s, show battles with the two drivers' names
  only. Japan's Radio Rewind (sampled every 17 s: onboards with a name plate only) and Jolyon Palmer's
  analysis on formula1.com (steering, rpm, speed, throttle and brake traces) show no battery value either.
- **Hungary.** The race highlights (_JeaXt_3Mhc), checked every 3 s from 1:00 to the podium and every 6 s
  before, show battles with names and the current gap, no battery value.
- Also checked, none with a battery value: China's Top 10 Onboards, a China race clip on formula1.com (no
  broadcast graphics) and a Formula 1 feature on Kimi Antonelli. Australia, dropped by GA2, was checked for
  the presence of a battery graphic only, at a size where no number can be read: none in its race
  highlights.

Gate G0 asks for at least 15 clear readings from at least 4 drivers. Count: 44 clear readings, 0 partial,
from 3 drivers (COL, HAM, LEC), all in China. **G0 is not met.** As the 2026-12-20 entry says, the pilot
stops, and the Gauge is reported as not checkable against broadcast readings from Formula 1's free videos.
`gauge.py score` has not been run, and no reading has been compared with the Gauge or with B1 or B2.

The transcript as taken (44 rows; the 14 lap-15 rows have no location yet, as no corner label was on
screen) has SHA-256 598b60a5a615b80a20155b5b7319a14a61512e860f55990d0ca4984400ba2d71. It stays out of the
repository, kept by Priyanshi Sharma, so that it can still serve a later registration blind; only this
SHA-256 and the counts are recorded here.

What stands without the readings is the power check (D1h, 2026-12-21): on simulated races the Gauge ranks
cars' charge with Spearman 0.78-0.87 and covers 94-96% of true values with its 80% bands. That is a test
of the method on its own model, not on a real car. Any further attempt to check the Gauge against real
charge is a new registration, made before its data is looked at.

## 2026-12-22 (later): Observability atlas, registered before any atlas solve

Why. The Gauge fits (2026-12-21) found that a charge-neutral lap-time-optimal lap changes with its
starting charge only where the battery reaches empty or full, so speed data can tell some charge levels
apart and not others. Two other public projects that tried to read 2026 battery use from speed reported
nulls. The atlas asks, for every 2026 circuit and from the solver alone, where public speed data could show
charge at all. It needs no real data and no broadcast readings.

What is computed (scripts/atlas.py). For each circuit, the nine charge-neutral optimal laps at 0, 0.5,
... 4 MJ, with the 2026 race rules of that event (configs/rules_2026_races.yaml), the Gauge's car file
(configs/car_2026_q_low.yaml) and half race fuel, exactly as `gauge.py levels` computes its middle load;
China, Japan and Hungary reuse the Gauge's saved solves. For each of the eight pairs of neighbouring
levels, the share of the lap (by distance) where the two laps' speeds differ by at least 2 km/h (OpenF1
speed is whole km/h). A pair is visible where that share is at least 5%. Reported for every circuit: the
eight shares, the number of visible pairs, the same count at 1 and 4 km/h, and the spread of the nine
lap times.

Circuits: the 20 whose saved track lies within check_tracks.py's bounds of the FIA centreline length.
Bahrain (held at Sepang) and the Netherlands have no centreline length on file and are left out.

Predictions, judged once on the 20 circuits:
- **P1, charge shows at the ends.** The mean share of the two end pairs (0-0.5 and 3.5-4 MJ) exceeds the
  mean share of the four middle pairs (1-3 MJ) at at least 16 of the 20 circuits.
- **P2, a blind middle.** At least 10 of the 20 circuits have at least one middle pair (1-3 MJ) that is
  not visible.
A circuit whose solves are missing or not all "ok" (strategy.solution_ok) counts against both. Both are
also reported on the 17 circuits not yet solved, because the Gauge's three races were seen while fitting.

Reported, not judged: how the number of visible pairs varies with circuit length and with the race
recharge limit per kilometre. Nothing in atlas.py is changed after the first atlas solve; a change is a
dated amendment here, with the reason.

## 2026-12-22 (later): Observability atlas result: P1 missed, P2 held

The 153 solves for the 17 new circuits ran on Kaggle at ca373e5 and are all "ok" (largest optimality gap
0.017 s). Before judging, each file was checked against the printed lap times and its saved track, and its
speeds integrate to its lap time within 0.05 s. `atlas.py table`, unchanged since registration, was run once.

| Prediction | Needed | 20 circuits | 17 new circuits | Verdict |
|---|---|---|---|---|
| P1, the end pairs differ more than the middle pairs | 16 of 20 | 13 | 11 of 17 | **missed** |
| P2, at least one middle pair (1-3 MJ) not visible | 10 of 20 | 15 | 13 of 17 | **held** |

At 1 and 4 km/h instead of 2, P1 counts 14 and 15 (still missed) and P2 14 and 18 (still held).

What the map shows (docs/atlas.png; described after the verdicts, not predicted):
- Below 1.5 MJ every pair is visible at every circuit (60 of 60). The 31 pairs that are not visible all lie
  above 1.5 MJ: 3 circuits at 1.5-2 MJ, 6 at 2-2.5, 12 at 2.5-3, 7 at 3-3.5 and 3 at 3.5-4.
- In 13 of those 31 the two optimal laps are the same lap (speeds within 0.01 km/h everywhere), as expected
  where neither charge reaches empty or full. The atlas solves did not save the charge trace, so that
  reason is not checked here.
- P1 failed because the blind band is not in the middle. It sits high, mostly 2-3.5 MJ, and moves with the
  circuit. The charge level here is the one at the slowest corner, where each solver lap starts; P1 did
  not allow for that choice of reference point.
- Belgium, Azerbaijan, Mexico City and Miami have no blind pair. Monaco has the fewest visible pairs (4 of
  8), then Austria, Singapore and Madrid (5).
- Visible pairs against circuit length: Spearman 0.46; against the race recharge limit per kilometre: -0.35
  (20 circuits, no test registered).

Limits. These are the solver's fastest laps with one car model at half fuel; a real driver need not drive
them, so "visible" means a difference exists in the model, not that an estimator could use it. The 13
same-lap pairs are the strongest statement: on these optimal laps no speed-only method can separate those two
levels. The other 18 blind pairs do differ, but over less than 5% of the lap.
Three visible pairs (Italy 1.5-2 and 3-3.5 MJ, Las Vegas 2-2.5) join laps whose times agree within their
optimality gaps, so the solver may have returned two answers to one problem there; counting them as no
difference gives P1 14 and P2 15, the same verdicts. Numbers: results/atlas/atlas.csv, summary.json and
report.json (scripts/atlas_report.py, written after the verdicts).

## 2026-12-22 (later): Two follow-ups to the atlas, designs fixed before their numbers

**1. How well could charge be read from one lap? (scripts/atlas_bound.py; descriptive, nothing judged.)**
Written after the atlas result and before any lap of the data below was opened. For each atlas circuit, with
the nine charge levels equally likely and the answer scored by root-mean-square error (always answering 2 MJ
gives 1.29 MJ):
- *Floor*: no noise and the car known perfectly. The error left comes only from different charges that give
  the same optimal lap (speeds within 0.01 km/h everywhere), so on these laps no speed-only method can do
  better. Also given with laps within 1 km/h everywhere taken as the same, near the whole-km/h resolution of
  the public feed.
- *Field*: the error of one good method when real lap-to-lap scatter is added to the optimal laps. Scatter is
  the speed difference of consecutive clean laps over the square root of 2, on a 50 m grid, from the 2026 race
  laps of github.com/TracingInsights/2026 (Apache-2.0, commit c630979e). Clean: green flag, slick tyres, same
  stint, no pit stop, not lap 1, lap time within 2% of the stint's median. The method is the posterior mean
  under a Gaussian model of that scatter (Ledoit-Wolf covariance, one temperature), fitted on half of the
  drivers and tested on the other half, both ways. A circuit with fewer than 200 lap pairs is left out.
The field error is one method's, not a bound. It is optimistic because the car is known perfectly, and
pessimistic because real scatter includes real changes in battery use. Cramer-Rao bounds were not used: where
two charges give the same lap they are infinite and say nothing about the size of the error.

**2. Observability atlas under the 2027 rules (scripts/atlas_2027.py; registered, judged once).**
From 2027 the MGU-K drives with at most 300 kW without Overtake (350 in 2026), the fuel flow rises 5%,
harvesting may reach 375 kW and the charge window grows from 4 to 4.5 MJ (sources in configs/car_2027.yaml,
checked on 2026-12-03). The atlas is solved again with those limits on the same car file, tracks, half race fuel,
0.5 MJ steps and visibility rule (2 km/h over 5% of the lap), so that only the rules differ. Each circuit keeps its
2026 race recharge limit, as the 2027 forecast does. The speed-dependent deployment curves (FIA-F1-DOC-111)
are not public, so all circuits are solved for both ends of the forecast's family: a taper from 280 km/h and
no taper. Super-clipping is limited at 375 kW only; the 2027 event limits are not known. The 2026 atlas is
known; no 2027 atlas lap has been solved for these circuits.

Blind width is 0.5 MJ times the number of pairs that are not visible. Predictions, on the 20 atlas circuits:
- **B1, harder to read.** The blind width is larger in 2027 than in 2026 at at least 12 circuits, for both
  curves. Why: less electric power against a stronger engine and a larger window should leave more laps that
  reach neither empty nor full.
- **B2, a low battery still shows.** All three pairs below 1.5 MJ are visible at at least 18 circuits, for
  both curves.
A circuit whose solves are missing or not all "ok" counts against both. Circuits that get narrower are
reported too. When the FIA publishes the curves or the event limits, the atlas is solved again with them as a
dated addition; these verdicts stand.

## 2026-12-22 (later): Best one-lap charge error, result (descriptive)

`atlas_bound.py` was run as fixed above, on 15,835 lap pairs from 18 to 22 drivers per race. All 20 circuits
had at least 200 pairs. Always answering 2 MJ gives 1.29 MJ.
- *Floor*: above zero at 10 of 20 circuits (0.12 or 0.24 MJ), even with a perfectly known car and no noise.
  With whole-km/h speeds, above zero at 13.
- *Field*, one lap with real scatter added: median 0.29 MJ over the circuits, from 0.06 (Belgium) and 0.07
  (Azerbaijan) to 0.38 at Monaco, Austria and Madrid, before the three races below. The error is larger from
  2 MJ up than at 1.5 MJ and below at 17 of 20 circuits (median 0.37 against 0.12 MJ).
- *Broken speed data*. The scatter is 5 to 10 km/h at 17 circuits, but China had 22, Japan 17 and Hungary 58. A screen
  was therefore added after the first run (lap pairs more than 15 km/h apart on average are dropped); the
  registered columns did not change. It drops 36% of the pairs in China, 23% in Japan and 93% in Hungary, and
  at most 10% elsewhere. Screened, the field error is 0.20 MJ in China and 0.13 in Japan; Hungary has too few
  pairs left. Over the 19 other circuits the screened median is 0.20 MJ.
- Hungary's fault is in both sources: 79% of consecutive samples repeat the speed in this FastF1-derived copy,
  against 78% in OpenF1 (2026-12-20), and only 28% of its laps integrate to within 2% of the median length. A
  fault in Formula 1's own feed is the likely reading, not one in OpenF1.

What it means. The levels are 0.5 MJ apart, so these errors say how often neighbouring levels are confused, not
a precision within a step. If the car were known perfectly and driven optimally, one lap would be enough to
place its charge within a few tenths of a MJ at most circuits. The Gauge, which has to learn each car's own
offset from the same laps and reads fewer speeds, gives 80% bands 1.0 to 1.8 MJ wide (2026-12-21). The two
measures are not the same, but the gap suggests that knowing the car, more than the speed trace, limits an
outside reading, except in the blind band. That is a reading of the numbers, not a tested claim.

## 2026-12-22 (later): Hungary's race data fails at one moment, for every car

Follow-up to the broken-data note above, on the same FastF1-derived copy (TracingInsights/2026, c630979e).
Speed or rpm changes were counted in 10 s bins for all 22 cars of the 2026 Hungarian GP race.
- Until 13:12:00 UTC on 26 July (lap 6) the median car shows about 7 to 8 changes a second in this merged copy.
  In the 10 s from 13:12:00 it drops to 3.3, then stays between 2.0 and 2.9 to the end of the window (13:15).
- Consecutive samples repeat the speed 5-6% of the time in laps 1 to 5, 15% in lap 6 and 76-81% in every later
  lap checked (7, 8, 30, 60, 68-70). The longest time speed is held rises from about 0.6 s to 3.5-4.7 s.
- One moment for every car points to the feed, not to any car. The rpm channel stalls with it (71-75% repeats),
  so the first draft of the OpenF1 report was wrong to say that rpm kept changing. Laps 1 to 5 are sound.

Not checked yet: that OpenF1's own rows stall at the same moment.

## 2026-12-22 (later): Both data faults confirmed, and the Japan pole lap explained

- **Hungary, OpenF1's own rows** (session 11342, downloaded fresh; drivers 1, 12, 16, 44 and 63): 3.4 to 3.7
  speed or rpm changes a second from 13:10 to 13:12 UTC, 1.1 to 1.3 from 13:12 to 13:14. The stall at 13:12:00
  is in both public copies.
- **Japan qualifying, car 12, lap 11** (pole, 88.778 s): OpenF1's speeds integrate to 5,388 m; the next seven
  drivers' fastest laps give 5,749 to 5,786 m. In the FastF1-derived copy (5,390 m) speed is 189 km/h and rpm
  11,535 on every sample from 62.97 s to the end of the lap (06:50:04 to 06:50:29 UTC), throttle reads 104,
  which is not a percentage, and the position channel still moves 1.76 km. So the last 26 s of the lap were never
  measured. This is why the track built from it was 7% short (2026-12-20). The rebuilt track does not use it.

## 2026-12-22 (later): 2027 observability atlas, result: B1 and B2 held

The 400 solves ran on Kaggle at 77a9d87 and are all "ok" (largest optimality gap 0.024 s). Before judging, each
file was checked against the printed lap times, its track and its own speeds (lap time within 0.05 s).
`atlas_2027.py table`, unchanged since registration, was run once.

| Prediction | Needed, at both curves | Taper from 280 km/h | No taper | Verdict |
|---|---|---|---|---|
| B1, the blind width is larger in 2027 | 12 of 20 | 20 | 15 | **held** |
| B2, all pairs below 1.5 MJ are visible | 18 of 20 | 19 | 19 | **held** |

With no taper one circuit gets narrower (Japan) and four do not change. The B2 exception is Monaco at both ends.
At 1 and 4 km/h instead of 2 the B1 counts are the same and B2 is 20 and 19.

Described afterwards, not predicted:
- Summed over the 20 circuits the blind width grows from 15.5 MJ to 23.5 (no taper) and 33.5 MJ (taper).
- The larger window is not the whole reason: as a share of the window (4 MJ, then 4.5) the blind part still grows
  at 15 and 20 circuits.
- The charge traces were saved this time. In 70 pairs the two optimal laps are the same lap, and in none of them
  does the battery come within 5 kJ of empty or full. This fits the reason given, but not checked, for the 2026
  atlas: where neither limit is reached, the starting charge need not leave a trace on the optimal lap.
- The reverse does not hold every time. Of the 290 pairs that differ, 259 reach a limit in at least one lap and 31 in
  neither. Some of those 31 differ by under 1 km/h, others by up to 14 km/h; the cause was not looked into.

Limits. The same as for the 2026 atlas (one model car, optimal laps, half fuel). The FIA's 2027 deployment curves and
event limits are not public; the two curves are the ends of an assumed family, and each circuit keeps its 2026
recharge limit. The atlas will be solved again when they are published, and these verdicts stand.

The Hungary fault was reported by Priyanshi Sharma as OpenF1 issue #548 on 2026-12-22.

## 2026-12-22 (later): Japan's hindcast and forecast rows on the rebuilt track, plan written before any solve

This closes the first "to do" of the 2026-12-20 entry on Japan's short track, before the branch goes to `main`.
What is run, with the code and grid of the certified re-run (2026-11-13) and only the track file changed:
- `fia_fix.py --cars original --caps 250 350 --events Japan` (the hindcast's two rows);
- `forecast_2027.py --events Japan` (four curves, two super-clipping limits).

Check first: the same two scripts, on the machine that solves Japan, must repeat China's ten recorded solves
(results/fia_fix_calendar_c and results/forecast_2027_a, unchanged track): lap times within 0.01 s and speed drops
within 0.5 km/h. If not, Japan's numbers are not read. `scripts/japan_rebuilt.py` applies the check and makes the
comparison; fed the recorded solves, it returns the published figures (Spearman 0.58, 13 of 16, 14 "less").

Machine: Kaggle T4 x2, as the originals (`scripts/kaggle_japan_rebuilt.md`). One China solve was tried first on a
2-core CPU and stopped unfinished after nine minutes. No Japan solve on the rebuilt track was run with these settings.

How it is reported: Y1 (Spearman 0.6 or more), Y2 (80% of races or more) and the forecast rule are recomputed with
Japan's new rows and the other circuits' recorded ones, and shown beside the originals. The verdicts of record and
the frozen forecast file (results/forecast_2027.csv, SHA-256 73961e97...310f) are not changed, whatever comes out.
No outcome is predicted: the direction the error pushed Japan's numbers is not known.

The README now says in Limitations and beside findings 8 and 12 that Japan's model results used the short track; until
today only this log did.

## 2026-12-22 (later): Japan on the rebuilt track, result, and the plan for its remaining runs

**Result.** Kaggle run at e78fe3b, twenty solves, all converged (largest gap 0.004 s). The check passed exactly: China's
ten solves repeat the recorded lap times and speed drops with no difference. Beside the records:

| | Recorded, short track | Rebuilt track |
|---|---|---|
| Japan, model speed drop (real laps: 46.0 km/h) | 28.7 km/h | 42.1 km/h |
| Y1, ranking of 16 races (0.6 needed) | 0.58 (95% 0.10 to 0.86) | 0.66 (95% 0.19 to 0.91) |
| Y2, races where model and real laps agree | 13 of 16 | 13 of 16 |
| C1, more super-clipping energy under 350 kW | 15 of 18 | 15 of 18 (Japan 3.85 to 4.06 MJ) |
| C2, more of it below 200 km/h | 13 of 18 | 13 of 18 |
| C3, no circuit slower | 18 of 18 | 18 of 18 (Japan 0.11 s faster; 0.18 recorded) |
| 2027 forecast at Japan | less (-21.4 to -8.7 km/h) | less (-27.0 to -5.6 km/h) |

As the plan said, no verdict of record changes and results/forecast_2027.csv is untouched. Y1 with the corrected row
would have passed. That is reported, not claimed: leaving out Japan, Monaco, Hungary or Singapore puts it at 0.59, and
the interval is wide. The rule that no ranking of circuits is forecast stays.

One recorded statement is wrong on the rebuilt track. The energy price entry of 2026-11-21 says the recharge limit
does not bind at Japan, so more allowance is worth nothing there. The race solve at 350 kW is that study's 8.5 MJ solve;
on the rebuilt track the car recovers 8.49 MJ and the price is 0.20 s/MJ, not 0. EP2's medians do not move (0.06 and
0.24) and EP3 goes from -0.41 to -0.36, both still not held. EP1 needs the 8.0 MJ solve.

Not updated here: results/calibrated/hindcast.csv, which the race-week job fits on, still holds Japan's old row. With
the new one the leave-one-race-out scores are Brier 0.145 (0.144), error 7.4 km/h (7.7) and 13 of 16 inside the range
(13), so PF1, PF2, PS1 and PS2 would hold. Whether the 2027 job uses the corrected row is to be settled by a dated
amendment to the 2027 season protocol before the first 2027 session.

**Plan, written before any of these solves.** Every other Japan solve behind a reported number is repeated on the rebuilt
track with its original command (`scripts/kaggle_japan_rest.md`): lift-and-coast (LC1-LC4), air density (D1-D4), the two
calibrated cars (S1-S4), the qualifying push lap and its control (QL1-QL4), the energy price at 8.5 and 8.0 MJ
(EP1-EP3), the limit advisor at nine limits (LA1-LA3, and the networks trained on it, ML1-ML4, CP1, CP2), and the 2027
forecast with lift-and-coast. Check first: China's lift-and-coast and push-lap solves must repeat the record within
0.01 s and 0.5 km/h. `scripts/japan_rebuilt.py --tree` then builds a copy of the results folders with only Japan
replaced, and the original verdict scripts are run on it unchanged. The outcome is reported beside the recorded one for
every prediction named here, whether it moves or not; no verdict of record changes. No outcome is predicted.

## 2026-12-22 (night): Japan's remaining runs on the rebuilt track, result: no further verdict changes

Kaggle, solver code identical to 5a7d0e7 (the session still held the clone at e78fe3b; the two differ only in the README,
the log, japan_rebuilt.py, its test and the guide). 35 solves, all converged, largest gap 0.0042 s. The check passed
exactly: China's four lift-and-coast and push-lap solves repeat the record with no difference. The original verdict
scripts were then run unchanged on the folders with only Japan replaced (`japan_rebuilt.py --tree`).

| Study | Recorded | Japan on the rebuilt track |
|---|---|---|
| LC1, lift-and-coast used at 250 kW | 17 of 18 | 17 of 18 |
| LC2, less of it at 350 kW | 17 of 17, 12-49%, median 31% | the same |
| LC3, more super-clipping at 350 kW | 17 of 18 | 17 of 18 |
| Totals, lift-and-coast / super-clipping | 14.5 to 9.8 / 31.9 to 42.2 MJ | 14.4 to 9.8 / 30.6 to 40.7 MJ |
| LC4, (a) size ratio below 1.5, (b) ranking 0.6 | 1.64 and 0.59, not held | 1.64 and 0.64, not held on (a) |
| D2, ranking moves less than 0.05 with air density | 0.579 to 0.596, held | 0.659 to 0.633, held |
| D3, Y2 with air density | 13 of 16 | 13 of 16 |
| S1, S2, size ratio of the two calibrated cars | 3.30, 2.97, not held | the same |
| S3, their ranking | 0.66, 0.76, held | 0.74, 0.78, held |
| S4, their Y2 | 11, 12 of 16, not held | the same |
| QL1-QL4 | 0.45; 1.94; 0.45 against 0.60; 6 of 7 | the same (Japan is not among the 11 races) |
| EP1 | 18 of 18, held | 18 of 18, held |
| EP2, EP3 | 0.060 against 0.242; -0.41; not held | 0.060 against 0.242; -0.36; not held |
| LA1, LA2, LA3 | 20 of 20; 0.86; 6 of 17 | the same (LA2 and LA3 leave Japan out) |
| RL1, RL2, RL4 | not held | not held |
| 2027 forecast with lift-and-coast | 14 less, 4 none | the same at every circuit |
| ML1, ML4, error of network, linear, baseline | 2.15, 2.70, 4.94 s, held | 2.13, 2.76, 4.88 s, held |
| ML2, coverage of the network's own 90% intervals | 62%, not held | 67%, not held |
| ML3, ranking of network-advised limits | 0.66, held | 0.84, held |

D1 and D4 do not involve Japan. At Japan itself: the energy price is 0.200 s/MJ at 8.5 MJ and 0.264 at 8.0 (0 and 0.05
recorded), and the advised qualifying limit is 5.5 MJ.

Two notes. The networks were rerun with the versions in requirements-lock.txt; there the recorded data give the recorded
predictions to the last digit. With a newer JAX (0.12.1) the same data give 0.72 for ML3 instead of 0.66, so ML3's size
depends on numerical detail and should be quoted loosely; its verdict does not. And Y1 stays the only verdict that the
corrected track would change. CP1 and CP2 (conformal intervals) take longer to compute and follow in their own entry.

## 2026-12-23: Honest error bars with Japan on the rebuilt track: CP1 and CP2 still hold

The last item of the plan of 2026-12-22. `conformal.nested`, unchanged, was run on the limit advisor's solves with only
Japan replaced, with the versions in requirements-lock.txt; the held-out circuits were split over two processes, which
changes no fit (the means equal the ML run's to the last digit).
- CP1 held: the 90% intervals cover 90.6% of held-out rows (91.7% recorded; bar 80-97%).
- CP2 held: median half-width 4.22 s (4.24 recorded; bar 5.0).
Uneven by circuit as before: Belgium 4 of 9 limits covered, Miami 5 of 9.
Every Japan result named in the plan has now been repeated. Y1 is the only verdict the corrected track would change.

## 2026-12-23: Blind battery test on a real electric race car (EV), method and marks fixed before any real data

Why. No result of this project has been checked against a measured battery, because Formula 1 publishes none (Gauge,
G0 not met, 2026-12-22). An electric race car logs both its speed and its battery. This entry fixes how a lap from such
a car would be tested, before any team has been asked or any data seen.

What it can show. That battery energy can be read from speed when the car is known. It is the step that the known-car
results (finding 14) rest on. It says nothing about a rival whose mass, drag and engine power are unknown (finding 1).

Method (src/erslens/evblind.py). Speed gives the force at the wheels: acceleration, drag, rolling resistance, slope and,
where position is known, extra drag in corners. The team gives four numbers: mass, drag area, peak drive power, peak
regeneration power. Everything else (efficiencies, braking share sent to the motors, air density, auxiliaries, errors
in the stated mass and drag) is drawn 2,000 times from the ranges in PRIORS. The estimate is the median, with an 80%
interval, of net energy at the battery terminals per lap. A second estimate uses the same speed reduced to what F1's
public feed carries, about 3.7 values a second in whole km/h.

Order of work. (1) Speed, position and the four numbers are received. (2) `scripts/blind_ev.py seal` writes the
estimate and its SHA-256, which goes to the team before the measurement is opened; a sealed file is never overwritten.
(3) `score` compares it with the measured energy, once. The team's data stays out of the repository, and nothing about
it is published without the team's agreement; if they do not agree, this log says only that a test took place.

Marks, over all laps received:
- EV1: median error of net energy per lap at most 10%.
- EV2: measured energy inside the 80% interval on at least 60% of laps (on every lap if fewer than five).
- EV3: EV1's mark again, from the speed at F1's public quality.
- EV4, only with eight laps or more: Spearman between estimated and measured energy at least 0.7.

Checked on 300 simulated electric cars on this project's tracks (scripts/blind_ev_check.py, results/blind_ev), with wind,
load-dependent efficiency, cornering drag and wrong stated values that the method does not know of. Net energy: median
error 3.3%, nine cars in ten within 7.5%, 78% inside the 80% interval, and a small bias (-2.9%). At F1's public quality:
4.1%, 8.6%, 69% and -4.1%. The marks are looser than this because a real car will differ from a simulated one in ways
not thought of. One measure tried in the first simulated run, the energy curve along the lap against a straight line,
was dropped because it said little.

A change to the method or the marks after this entry is a dated amendment made before the measured energy is seen.

## 2026-12-23 - Correction: which battery levels look the same

The README said of finding 14 that a battery half full and one three-quarters full often look the same. That was an
overstatement: the atlas compares neighbouring levels, and the band blind at 12 of 20 circuits is 2.5 against 3 MJ, not
2 against 3 MJ. Compared directly, with the same mark (2 km/h over 5% of the lap), 2 and 3 MJ look the same at 5 of 20
circuits: Austria, Barcelona, Italy, Monaco and Spain. The sentence is corrected. No result, prediction or verdict changes.

## 2026-12-23 (later): Audit of the public text against the result files; eight statements corrected

After the correction above, findings 3 to 6 and 8 to 13, the forecasts, the calibration scores and the team comparison in the
README were recomputed from the committed result files with new code. No result, prediction or verdict changes. Corrected:

1. Finding 3 and its rows in finding 7: the permutation tests are one-sided and the text did not say so. One-sided p = 0.51
   (seven races) and 0.12 (season); two-sided they are 0.94 and 0.27. The season test has 14 races, without Australia, and
   gives 0.06 with FastF1's Australia added. The conclusion, no significant difference, is the same either way.
2. Finding 3: Spearman between straight length and clip share over 14 races is 0.83, not 0.84.
3. Finding 4: the difference between Gasly and Colapinto in China did not "disappear" after cleaning. One of Gasly's laps passes
   the checks, against 19 of Colapinto's, so they cannot be compared at that race.
4. Finding 6: Canada's lower quartile of time lost is 0.16 s, not 0.17 s (rounded twice).
5. Finding 8: Qatar was closed because its reference lap split the main straight, so its call was made on the wrong stretch
   (entry of 2026-11-30). The README gave only the 2 clean laps. Abu Dhabi, judged on 2026-12-06, was missing and is added.
6. Finding 9: the largest proven gap is 0.01255 s, so "within 0.0125 s" becomes "within 0.013 s".
7. Finding 13: the range of 3-23% by race is over the 16 races with at least 20 clean laps. Britain, with 18, is at 39%.
8. Dataset card and forecast page: forecasts.csv has 4 rows, not 3; Mexico City was called after its race but before its data
   was opened, so the calls were not all "made before races were run"; not every threshold was written down in advance,
   and two early hypotheses were stated before their tests but logged only afterwards (finding 7), which the README's opening
   also overstated; and Qatar's verdict was withdrawn, so "nothing published is ever edited" was too strong.

tests/test_readme_findings.py now rebuilds these sentences from the result files and fails if the README differs by a digit.
Not recomputed today: finding 7's rows on elevation, harvest power and the parametric fits, and finding 8's car calibration.
Not covered by a test: finding 8's S1-S7 table (read against its verdict files by hand
today, no difference found) and the GPU timings (same).

## 2026-12-23 (night): The model's optimal laps break an FIA rule; the rule added to the solver, PF1-PF5 fixed before any run

Why the model's speed loss is too large has been open since 2026-11-14. Comparing its laps with real race laps on the measured
straight (exploratory, saved profiles, no new solve): the model's car reaches a higher top speed (median 15 km/h over the 11
races where real cars clip) and then switches in one 5 m step from full deployment to full harvesting. At Barcelona real cars
reach the braking point still at their top speed (median loss 1 km/h); the model loses 24 km/h.

A real car may not switch like that. Section C Issue 21 (19 October 2026), read again today in the FIA's PDF:
- C5.12.4: at the start of a power-limited period, power demand may be cut by at most 150 kW, and that cut is held for 1 s.
- C5.12.5: demand may not rise again within the period, except with Boost.
- C5.12.6: while the ERS-K gives more than 100 kW DC, demand may fall by at most 50 kW in any 1 s where the power-limited
  distance exceeds 3500 m, 100 kW elsewhere.
- C5.12.7: ERS-K power may not fall faster than that, except where that rate would already take it below 100 kW, below
  210 km/h, off power, in a gearshift, or to meet the taper of C5.2.8.
This rule was read on 2026-11-03 and its rates noted for every race, and on 2026-11-21 as "not modelled" at Las Vegas. It was never
put into the dynamic programme, and the README spoke of "the model's 50 kW/s ramp", which only the parametric fit and a stress test
have. That sentence was wrong for the Strategy Lab.

Audit of the published laps (scripts/power_fall.py audit; results/power_fall/audit.csv; original car, results/fia_fix_calendar_c):
of the full-throttle runs of 1.5 s or more, 101 of 119 cut power faster than C5.12.6-7 allows under the 350 kW limit (101 of 118 under
250 kW), at 17 of 18 circuits; only Monaco has none. The 150 kW first cut is granted. Under other readings (mechanical instead of
electrical power, no speed exemption, a larger first cut, a 50 kW tolerance, a point-by-point test) the count was 98 to 106, always
17 circuits. Every result from these solves (findings 8 to 14, the energy price, the limit advisor, the 2027 forecast) is therefore
the optimum of a car freer than the rules allow. What that changes is not known yet and is what the runs below measure.

A second difference, found on the way and not changed tonight: the 350 kW of C5.2.7 and the taper of C5.2.8 are electrical DC power. The model
applies them at the wheels, so it deploys up to 368 kW DC (5% too much) and harvests at most 315 kW DC (10% too little). It is left for a
separate, later test so that one thing changes at a time.

The solver (src/erslens/power_fall.py) gains the previous point's electrical power as a third state. It uses the most lenient
reading: power is free at the start of each full-throttle run and may rise again. So it measures the least the rule can do. Checked on
the synthetic demo circuit only, no real circuit solved: with the limit set out of reach it gives the old solver's lap (72.047 s, same
grid); at 100 and 50 kW/s the laps are 72.108 and 72.212 s, and no run breaks the rule against 6 of 6 before. On the run's own grid
(0.25 m/s, 161 levels) the 100 kW/s lap is 72.089 s, 0.018 s from its replay, with a proven gap of 0.004 s.

Run: 18 circuits, original car, both caps, race limits, with the rule (results/power_fall/on) and with the same solver and grid (0.25 m/s,
161 charge levels) without it (results/power_fall/off). Japan on its rebuilt track. Judged once by scripts/power_fall.py judge. Before the
run, on the recorded laps with Japan rebuilt: median size ratio 1.90 over the 11 races where real cars clip, mean size error 11.1 km/h
over 16 races, 13 of 16 calls right.
- PF1: all 36 laps with the rule converge (0.05 s) and none breaks it. If this fails the rest is not judged.
- PF2: the median ratio of model to real speed loss, over the races where half or more of real laps clip, is below 1.5.
- PF3: the mean size error over the 16 races falls by a quarter or more.
- PF4: the clip-or-not call is right at 14 or more of 16.
- PF5: finding 9 survives: C1 (more super-clipping energy under 350 kW at 15 or more of 18) and C3 (never slower by more than 0.02 s).
Not certain, and said now: after the ramp a car may still go to full harvesting, only later, so the loss at the end of the straight could
stay as large. Reported beside the verdicts, not tested: the ranking (Spearman), lap times and energy moved. The recorded verdicts
of Y1, Y2, C1-C3 stay as recorded; the 2027 forecast stays frozen. If PF2 or PF3 fails, the rule is still kept for later solves, because
it is the rule.

## 2026-12-23 (day): The rest of the public text checked

While the PF1-PF5 run goes on, what yesterday's audit left out was recomputed from the result files: finding 7's rows on harvest power, the held-out
Italy test, the ramp and the taper; finding 8's car calibration; the fixed numbers in the text of the site's pages. All agree with their files except
one: finding 7 gave the ambiguity in time lost as about 17%, the value after the fixes; the first run, which decided the
verdict, gave 15.7%. Both are now stated. Taken from this log and not recomputed: the Spearman range of 0.54-0.88 against clipping duration and the
elevation test, whose inputs before the correction are not in the repository.

The site's four solver pages now say that their laps were solved without C5.12.6-C5.12.7, and the forecast page no longer calls the
solved lap "legal".

## 2026-12-23 (evening): PF1 fails, and the power-cut rule does not explain the size error

The 72 laps were run on the MacBook at commit 803139e and judged once by `scripts/power_fall.py judge`
(results/power_fall), Japan on its rebuilt track. The solver changes below came after it, so the run is reproduced from that commit.
- **PF1: not held.** No lap breaks the rule (0 illegal runs), but 32 of 36 converge. The four misses (prediction minus replay, bar 0.05 s):
  Australia 0.059 s (250 kW) and 0.072 s (350), Barcelona 0.0522 s (250), Japan 0.0503 s (250). As registered, PF2 to PF5 are therefore not judged.
- What the script printed for them, reported and not judged: median size ratio 1.99 without the rule and 2.65 with it (bar 1.5); mean
  size error 11.5 and 12.8 km/h; calls 13 and 13 of 16; Spearman 0.66 and 0.68; C1 17 of 18, C3 18 of 18.
- Could the four misses hide a success? No. Of the four laps only Japan's enters PF2 to PF4. For any speed loss from 0 to 80 km/h there,
  the ratio stays at 2.65, the size error at 12.67 or more against a bar of 8.64, and the calls at 13 or fewer.

So the rule does not explain why the model loses too much speed. It costs 0.11 s a lap on average (0 to 0.30 s). The speed loss grew by more
than 1 km/h at seven races (Canada by 11.5) and shrank at three (Austria by 7.1). The entry before the run named the likely reason: the car still
harvests fully after the ramp, only later. The rule stays in the solver, as promised, because it is the rule.

**A second fault, found while asking why four laps missed.** `optimal.py` charges 1 ms for every joule short at the finish line. Blurred by the charge
grid, that makes the best plan carry spare charge to the line, and a lap with spare charge is slower than it needs to be. The published solver
has the same penalty. Re-solved on its own full grid (0.125 m/s, 321 levels, 250 kW, no harvest price), with 1e-3 and then 1e-6 s per joule:

| Circuit | Lap, as published | Lap, gentler penalty | Spare charge | Speed loss |
| --- | --- | --- | --- | --- |
| Barcelona | 72.328 s | 72.311 s | 0.083 to 0.028 MJ | 24.8 to 23.4 km/h |
| Austria | 65.124 s | 65.093 s | 0.053 to 0.014 MJ | 29.6 to 29.1 km/h |
| Netherlands | 68.742 s | 68.731 s | 0.072 to 0.024 MJ | 29.1 to 28.7 km/h |

The README and the site said that solves are proven within about 0.01 s of the best lap "on the model". These laps disprove that. The bound holds on the
solver's own grid, which is what the log said on 2026-11-14 and what the public text now says. Size of the fault on these three: 0.011 to 0.031 s and
0.4 to 1.4 km/h, so it does not explain the size error either. Not checked: the other circuits, laps with a harvest price, and the
verdicts that rest on differences of a few hundredths of a second. No published number is changed today.

## 2026-12-23 (evening): Finding 14 solved again under the rules as written, AT1-AT4 fixed before the run

Finding 14, where a battery charge could show in the speed trace, came from the solver that ignored C5.12.6-7. It is the finding most
likely to be used by others, so it is solved again first. Changes, all together, because the question is now what survives and not which change does what:
1. The power-cut rule, 50 or 100 kW/s by circuit. All 20 rates are read from the FIA's documents (configs/power_fall_2026.yaml).
2. The limits of C5.2.7 and C5.2.8 as electrical power (`params.electrical_limits`): at most 350 kW DC each way, taper included.
   At the wheels that is 332.5 kW of deployment instead of 350, and 388.9 kW of harvesting instead of 350.
3. The finish penalty at 1e-6 s per joule, power levels every 12.5 kW instead of 25, and 350 kW itself among the commands.
4. Convergence judged by the lap and not by the prediction. The predicted time gathers a little grid blur at every step: on Barcelona it stays
   about 0.05 s above the replay while the replay itself moves by 5 to 12 ms from 161 to 321 charge levels. So each lap is solved on 161 and
   on 321 levels (speed step 0.5 m/s). A lap is solved if the two lap times agree within 0.05 s, the bar
   every earlier solve had against its replay, no full-throttle run breaks the rule, and it ends at most 5 kJ below its
   starting charge. A circuit counts as solved if all nine of its laps do.
Everything else is as registered on 2026-12-22: the car, half fuel, race limits, the nine charges, 2 km/h over 5% of the lap.

Seen before this was written, and only this: Barcelona, used to build the solver, at 2, 2.5 and 3 MJ without a harvest price. The step 2 to 2.5 MJ shows
(10% of the lap) and 2.5 to 3 MJ does not (0.2%); on the coarser grid 9% and 0.2%.
Barcelona was also solved once with its 7 MJ qualifying limit, to test the price search; there 2.5 and 3 MJ gave the same lap. No other
circuit was solved with these changes; the 18 of PF1-PF5 were solved with the rule alone, from 2 MJ only.

- AT1: every step below 1.5 MJ is visible at 18 or more of the 20 circuits (20 in the published map).
- AT2: 2.5 and 3 MJ look the same at 10 or more circuits (12).
- AT3: at least one step between 1 and 3 MJ is not visible at 10 or more circuits (15; this was P2).
- AT4: 19 or more circuits are solved.
A circuit missing or not solved counts against all four. Judged once, by `scripts/atlas.py --legal table`. If AT1 or AT2 fails, the README's sentence
that rests on it is withdrawn, whatever the reason. Reported beside the verdicts: the hidden range in MJ (15.5 over 20 circuits in the published
map), and how many of the 160 steps get the same answer on the coarser grid, and the largest lap-time difference between the grids. The published map stays recorded as it was; the 2027 map is not run again here.

## 2026-12-24: AT1-AT4 not held; finding 14's main statements withdrawn

The 180 laps were run on the MacBook at commit cc3323c and judged once by `scripts/atlas.py --legal table` (results/atlas_legal).

| Mark | Needed | Result | All 20 circuits, not judged | Published map |
| --- | --- | --- | --- | --- |
| AT1: every step below 1.5 MJ visible | 18 | 13, not held | 20 | 20 |
| AT2: 2.5 and 3 MJ look the same | 10 | 7, not held | 8 | 12 |
| AT3: a step between 1 and 3 MJ not visible | 10 | 8, not held | 11 | 15 |
| AT4: circuits solved | 19 | 13, not held | | 20 |

Hidden steps: 19 of 160 over all 20 circuits (9.5 MJ), 31 in the published map (15.5 MJ). 16 steps changed their answer, 14 of them from hidden to visible.
158 of 160 steps get the same answer on the coarser grid. The largest lap-time difference between the grids is 0.086 s (Silverstone, 0 MJ).

As registered, the README's sentences that rest on AT1 and AT2 are withdrawn. AT2 does not depend on the failed laps: with every circuit counted it is 8 of 20.
AT1 fails only because circuits failed the solver's checks, but the rule was "whatever the reason", so it goes too.

**Why 21 laps failed, and it is the solver.** Seven circuits: China 7 laps, Belgium 5, Silverstone 4, Las Vegas 2, Abu Dhabi, Australia and Azerbaijan 1 each.
- Silverstone's four, from 0 to 1.5 MJ, differ between the grids by 0.053 to 0.086 s.
- The other 17 agree within 0.05 s, so they fail on charge or on the rule. Two were solved again: Australia at 4 MJ ends 15 kJ short and China at 2.5 MJ 54 kJ
  short, both without an illegal run. The finish penalty chosen yesterday (1e-6 s per joule) is too gentle there. It was tried on Barcelona, Austria and the
  Netherlands, none of which had a harvest price, and not on harder laps. That was too little testing before a registration.

**A third fault of the same kind.** The penalty that enforces the power-cut rule (1e-5 s per watt) is also blurred by the grid. Silverstone at 0.5 MJ, no harvest price,
end charge within 2 kJ, 321 charge levels: 88.452 s with 1e-5, and 88.374 s with 1e-6, still with no illegal run. The two speed traces differ by 2 km/h or more over 28% of the lap. On
641 levels the gentler one gives 88.369 s and the same trace to within 2 km/h. So laps that passed the checks yesterday can still be wrong, above all where the rule is
50 kW/s, and the all-circuit counts above are information and not a new finding. The PF1-PF5 run used the same penalty; its size ratios carry the same doubt.

What happens next, in this order: the solver is corrected (end charge met by a searched price instead of a penalty with a kink, a gentler rule penalty raised only
if a lap is illegal, and two grids compared by speed trace as well as lap time); it must pass on the laps that failed here, at Silverstone first; only then is a new
map registered. No number from it will be quoted before that.

## 2026-12-24 (evening): the solver corrected and checked, and the battery map registered again (BM1-BM4)

**What changed in the solver** (`power_fall.solve_converged`), all three after the faults recorded this morning:
1. The end charge has a price that is searched until the lap ends within 5 kJ of its starting charge. There is no penalty with a kink any more. Energy
   left over is accepted only where its price is zero.
2. The price of breaking the power-cut rule starts at 1e-6 s per watt instead of 1e-5 and doubles only if a lap breaks the rule.
3. A lap counts only if two grids give the same one: lap times within 0.05 s, and at most 1% of the lap 2 km/h or more apart. The grids have 161, 321 and, when the first
   two disagree, 641 levels of charge.

**How it was tested, before this registration.** 71 solves of 69 different laps on public GitHub runners (workflow solver-check, branch solver-fix), printing only the checks and lap times and never
which battery steps are visible. The first set held all 21 laps that failed yesterday and 24 others, over all 20 circuits: 44 of 45 passed. The one that did not (Silverstone, 1.5 MJ) found no lap, because the
search went back and forth over a jump between two strategies. Its steps now shrink, and it passes; so do all 26 laps of a second set, that one included.

**An independent check.** `whole_lap.py` solves a lap in a different way: one nonlinear program for the whole lap, with no grid. It uses the same car, and its laps replay in the
simulator to the same time. It is a local method, so it can show that a lap is not the best and never that it is. It covers the older solver of findings 8 to 13, without the power-cut rule. On
three published laps (250 kW, 2 MJ):

| Circuit | Published lap | Independent lap, replayed |
| --- | --- | --- |
| Barcelona | 72.328 s | 72.350 s |
| Austria | 65.124 s | 65.167 s |
| Netherlands | 68.742 s | 68.708 s |

At the Netherlands it beats the published lap by 0.034 s, confirmed by the simulator. So the published laps can be that far from the best on the model, not 0.01 s. At the other two the published lap is the
better one.

**The map again.** Same car, half fuel, race limits, nine charges, and the same definition of visible (2 km/h over 5% of the lap). Same FIA limits as in the first run under the rules as written.

What is already known: yesterday's run (results/atlas_legal), whose counts over all 20 circuits were 20, 8 and 11. So these are not blind predictions. They ask whether that picture survives a solver that passes its checks.
- BM1: every step below 1.5 MJ is visible at 18 or more of the 20 circuits.
- BM2: 2.5 and 3 MJ can be told apart at 11 or more circuits. This is the opposite of the sentence withdrawn this morning.
- BM3: at least 150 of the 160 steps get the same answer, visible or not, as in yesterday's run.
- BM4: 19 or more circuits are solved, all nine laps each.
A circuit missing or not solved counts against all four. Judged once, by `scripts/atlas.py --balanced table`, on GitHub's runners: the workflow battery-map starts from the branch map-2026-1 at the commit that holds this entry, and
keeps its files on the branch results-map-2026-1. Whatever it gives becomes the map of record for the rules as written, and the README will say so in the same words for a pass or a fail. The 2027 comparison is solved again only after this.
(Changed before the run: the entry first said a tag. The run starts from a branch instead; nothing else changed.)

## 2026-12-24 (night): the blind battery test applied to a public recording, sealed before the battery column is opened

A real electric car on a real circuit, with its battery power recorded, turned out to be public: a Tesla Model 3 Performance in Track Mode, driven at Laguna Seca on
9 October 2020 and published by Adrian Cockcroft (github.com/adrianco/r-tesla-telemetry, commit 12a1e47, Apache 2.0, file SHA-256 dcb1cb96...413482). The method and the marks EV1 to EV3 were
fixed in the entry of 2026-12-23, before any real data. This entry adds only what that test asks the owner of the car for, and the seal. It is a road car on a track and not a Formula 1 car: it tests the step from
speed to battery energy for a known car, on real tyres, wind, slope and efficiency.

**How it was kept blind.** A script split the file into speed, position, pedals and time, and a second file with the power and charge columns (SHA-256 of the second file 6b77c803...f4008d4), which was not opened or
printed. Laps used: 2, 3 and 4, the three complete ones. Lap 0 and 1 are the way to the start, lap 5 stops halfway. Fewer than five laps, so EV2 needs every lap inside the interval and EV4 does not apply.

**The four numbers**, from public sources and not from the owner: mass 1,928 kg (evspecifications.com, taken to include the driver), drag area 0.51 m2 (Cd 0.23 on an estimated 2.2 m2), peak drive power 380 kW at the
battery (348 kW at the motors), peak regeneration 100 kW at the wheels (owners report at most 85 kW at the battery). The owner's tyres, passengers and Track Mode settings are not known. Slope is not in the file, and is left out because a
lap ends where it began.

**Measured energy**, defined now: the time integral of the column Power Level (kW) over each lap, with the sign that makes full throttle positive.

The sealed estimate is results/blind_ev_tesla/sealed.json, SHA-256 4ba457c40eeea1798ebcd85801b5b383768a775cf52d29cd7a375723a3ebc947. It will be scored once with `scripts/blind_ev.py score`, and the result recorded here whatever it is.

## 2026-12-24 (night): the blind battery test, scored once: EV1 and EV3 held, EV2 not held

Scored after commit 9ea40c9, which holds the sealed estimate, was public. `scripts/blind_ev_public.py` repeats it.

| Lap | Sealed estimate, 80% interval | Measured | Error |
| --- | --- | --- | --- |
| 2 | 2.77 kWh (2.52 to 3.04) | 2.81 kWh | -1.2% |
| 3 | 3.52 kWh (3.23 to 3.82) | 3.95 kWh | -10.9% |
| 4 | 3.19 kWh (2.90 to 3.50) | 3.42 kWh | -6.7% |

- EV1 (median error at most 10%): 6.7%, **held**.
- EV2 (every lap inside its interval): 2 of 3, **not held**.
- EV3 (EV1's mark at the quality of Formula 1's public feed): 6.8%, **held**.

This is the first result of the project compared with a measured battery. What it supports: for a car whose mass, drag and power limits are known, speed alone gives the net battery energy of a
lap to within about a tenth. What it does not: it is one road car, one driver and three laps, it says nothing about a car whose numbers are unknown (finding 1), and nothing about Formula 1.

Seen afterwards, not predicted. All three estimates are low, by 6.8% in total, so there is a bias and not only scatter. During the lap the estimate falls behind in the middle and recovers most of it by
the end, which is what leaving out the slope would do at a circuit that climbs and descends; this is not tested. The car's own charge reading falls 15.5 points over the three laps. For a usable pack of about 75 kWh that is
about 11.6 kWh, against 10.2 kWh from the integral of its power reading, so the measured value has an uncertainty of its own, of the size of our error, and if the charge reading is the right one our error is larger.

## 2026-12-25: the battery map again: BM1 to BM4 all not held

Run 51639563674 on GitHub's runners, from the branch map-2026-1 (predictions fixed there before the run); files and verdict on the branch results-map-2026-1, copied unchanged to results/atlas_balanced.

| Prediction | Needed | Got | |
| --- | --- | --- | --- |
| BM1: every step below 1.5 MJ is visible | 18 circuits | 13 | **not held** |
| BM2: 2.5 and 3 MJ can be told apart | 11 circuits | 5 | **not held** |
| BM3: same answer as in the first run under the rules | 150 of 160 steps | 100 | **not held** |
| BM4: the circuit is solved, all nine laps | 19 circuits | 13 | **not held** |

One cause runs through all four. In 9 of the 180 laps, at seven circuits (Australia and Britain 1.5 MJ, Japan 2.5, Las Vegas 2 and 3.5, Mexico City 0.5 and 2.5, Miami 0.5, Qatar 3.5), the search for the two prices found
no lap at all, and a circuit with one lap missing counts as missed. At the 13 solved circuits every step below 1.5 MJ is visible, and 2.5 and 3 MJ look the same at 8. That is information and not a pass: the marks were set for 20 circuits.

It is a fault of the search and not of the circuits. The map starts each lap's search from the neighbouring charge's prices. Las Vegas at 2 MJ, which failed here, passed when it was solved on its own from the
standard prices (entry of 2026-12-24). The 71 trial solves before the run all started that way, so they did not test what the map does. `solve_restarting` now tries five starting prices before it gives up, and the seven
circuits are solved again with it (branch restart-1, results/atlas_restarted). **BM1 to BM4 stay not held whatever comes back**; the second set only completes the map, and no new prediction is attached to it.

## 2026-12-25 (night): why the model loses too much speed: it drove qualifying corners and was compared with race laps. RP1 to RP5 fixed before the run

The model's speed loss on the straight has been about twice too large since 2026-11-14, and no test has explained it. Four causes were ruled out first, exploratory, on Barcelona, Austria and the Netherlands:
more battery loss, more drag and a weaker engine each make the loss larger, and holding top speed to the braking point costs the model 0.09 to 0.27 s a lap, so it is not that the lap time does not care.

**What was found by looking at real race laps** (FastF1-derived copies, github.com/TracingInsights/2026 at c630979, up to 24 clean laps of eight drivers per race):
- *Corners.* The track files take their corner speeds from the fastest qualifying lap. Real race laps take the same corners at 0.86 to 0.99 of that. A slower corner needs more braking, which charges the battery for nothing, and leaves
  a longer straight to spend it on. That the track is a qualifying lap's was written here on 2026-11-16 as one of two mismatches, but the test then changed the battery and the comparison, never the corners.
- *Push out of corners.* Between 180 and 220 km/h real cars at full throttle put down at most about 10.4 kN (90th percentile). The model allowed 14 kN.
- *Charging in corners.* Formula 1's own guide to the 2026 rules lists part throttle among the ways to harvest, beside braking, lifting off and super-clipping. The model could charge with the engine at a
  constant-speed corner but not while slowing for one. That is now an option (`engine_charges_in_corners`, off by default, so every earlier result is unchanged).

None of the three numbers was chosen by looking at the speed loss. Each circuit gets one corner ratio, the median over its corners, with braking scaled by its square; the push is one number for all circuits, from the four explored ones.
Everything is in configs/race_inputs_2026.json, written by `scripts/race_inputs.py measure`. Hungary is left out: its race telemetry stalls (entry of 2026-12-22) and none of its 24 laps follows the circuit. The filter that decides
this (within 3% of the length, correlation 0.55 with the track's speed profile) was first tighter (1%, 0.75) and also threw out Monza, whose laps integrate 2% short; it was loosened before any solve with these inputs on a tested race.

The four explored circuits, main solver with the FIA's power-cut rule, speed loss in km/h:

| Circuit | Real | Qualifying corners | Race corners | + push | + charging in corners |
| --- | --- | --- | --- | --- | --- |
| Barcelona | 1 | 27.1 | 9.0 | 6.7 | 2.9 |
| Austria | 5 | 27.7 | 11.7 | 14.0 | 2.1 |
| Netherlands | 4 | no lap found | 21.3 | 8.5 | 8.5 |
| China | 15 | 16.4 | 10.7 | 6.9 | 6.2 |

These four shaped the test and are not evidence for it. China gets worse, so the new model may lose too little speed where real cars lose much.

**The test.** The 14 other races with usable data: Japan, Miami, Canada, Monaco, Belgium, Italy, Spain, Azerbaijan, Bahrain, Singapore, the United States, Mexico City, Las Vegas, Abu Dhabi. Their real speed losses are published here
and known; what is not known is any lap of the model with these inputs on them. Ten of the 14 clip in half or more of real laps. Four laps each, half-full battery, 250 kW before Miami and 350 kW after. The last column's model is judged ("race"):
- RP1: its lap passes the solver's checks at 13 or more of the 14 races.
- RP2: the median ratio of model to real speed loss, over the clipping races, is between 0.67 and 1.5.
- RP3: its mean size error is at most 0.6 of the error with qualifying corners, over the races where both laps pass.
- RP4: the clip-or-not call (3 km/h) is right at 12 or more of 14, and at no fewer than with qualifying corners.
- RP5: Spearman between model and real loss is 0.6 or more.
A failed lap counts as a wrong call and is left out of the sizes. The other two columns are reported and not judged. RP3 is the one I expect to hold; RP2 and RP4 can fail from losing too little speed, as Austria (2.1, a wrong call) and China show.
Judged once by `scripts/race_inputs.py judge` on the laps that GitHub's runners solve from the branch race-test-1. If RP2 to RP4 hold, race inputs replace qualifying corners in every later race comparison; if not, that is written in the README as plainly.

## 2026-12-25 (night): the seven circuits solved again: 17 of 20

Run 51653665364 (branch restart-1), files in results/atlas_restarted, counted by `scripts/atlas.py --restarted table`. Of the nine laps the search had missed, restarts found five (Australia 1.5 MJ, Britain 1.5, Las Vegas 2 and 3.5,
Qatar 3.5) and not four (Japan 2.5, Mexico City 0.5 and 2.5, Miami 0.5). So starting prices were only part of the fault. At the 17 solved circuits every step below 1.5 MJ is visible, and 2.5 and 3 MJ
can be told apart at 7 and look the same at 10. This describes the map; no prediction was attached, and BM1 to BM4 stay not held.

## 2026-12-25 (later): RP1, RP2 and RP5 held, RP3 and RP4 not held: the race inputs are not adopted

Run 51662313824 (branch race-test-1, commit 7c17266), files on the branch results-race-test-1 and in results/race_inputs. Judged once with `scripts/race_inputs.py judge`, after all 14 races had finished.

| Prediction | Needed | Got | |
| --- | --- | --- | --- |
| RP1: the lap passes the solver's checks | 13 of 14 | 14 | held |
| RP2: median model / real loss where cars clip | 0.67 to 1.5 | 0.82 | held |
| RP3: mean size error against qualifying corners | at most 0.6 | 0.67 (6.1 against 9.0 km/h) | **not held** |
| RP4: clip or not called right | 12 of 14, and no fewer than with qualifying corners (13) | 12 | **not held** |
| RP5: Spearman with the real losses | 0.6 | 0.62 | held |

As written before the run, race inputs replace qualifying corners only if RP2 to RP4 all hold. They do not, so nothing published changes to the new inputs. RP3 was the one I expected to hold, and it failed.

Speed loss in km/h:

| Race | Real | Qualifying corners | Race corners | + push | + charging in corners (judged) |
| --- | --- | --- | --- | --- | --- |
| Japan | 46 | 41.2 | 35.4 | 32.7 | 6.7 |
| Miami | 15 | 10.8 | 5.0 | 0.9 | 1.5 |
| Canada | 16 | 31.5 | 28.3 | 26.2 | 12.7 |
| Monaco | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Belgium | 12 | 28.4 | 18.6 | 14.1 | 10.1 |
| Italy | 8 | 34.7 | 29.8 | 30.3 | 12.1 |
| Spain (Madrid) | 12 | 7.6 | 5.2 | 3.0 | 3.0 |
| Azerbaijan | 13 | 34.7 | 27.1 | 21.7 | 16.6 |
| Bahrain | 2 | 5.1 | 3.8 | 3.7 | 3.7 |
| Singapore | 0 | 1.6 | 1.6 | 1.1 | 1.1 |
| United States | 8 | 9.2 | 7.8 | 5.1 | 5.1 |
| Mexico City | 1 | 1.2 | 1.2 | 0.0 | 0.0 |
| Las Vegas | 12 | 26.1 | 27.4 | 31.1 | 14.7 |
| Abu Dhabi | 7 | 19.3 | 13.5 | 10.1 | 5.9 |

**Seen afterwards, no verdict attached.** The typical size is no longer twice too large (median ratio 2.07 before, 0.82 now). The six races where the old model was most too large all come close: Canada, Belgium, Italy, Azerbaijan, Las Vegas and Abu Dhabi are
within 4.1 km/h, from 12 to 27 too large. What fails is the other end. Japan alone, 6.7 against a real 46, is 2.8 of the 6.1 km/h mean error; without it the errors would be 3.5 against 9.4. That is not a reason to
leave Japan out: it is the race with the most super-clipping of the season, and a model of super-clipping that misses it is missing something. Miami, Spain and China also lose too little. The call lost to the old model is Miami.

Charging in corners is the step that breaks Japan (32.7 to 6.7) and also the one that mends Italy and Las Vegas. As coded, the engine may charge at the motor's full harvest limit whenever the car slows at the corner limit. Real cars may do so much less.
How much they do is the open question, and it has to be measured in some other way than from the speed loss, or the model would be fitted to the answer. Every race measured here has now been looked at, so the next version can only be tested fairly on races of 2027.

## 2026-12-25 (morning): how much real cars charge in slow corners, read from Formula 1's own battery graphic

Yesterday's entry said the engine may charge too freely in corners in the model, and that this must be measured without using the speed loss. There is one source: the battery percentage that the
broadcast showed at China. Exploratory; nothing was predicted.

**What is spent.** The readings transcribed on 2026-12-22 (SHA-256 598b60a5..., entry of that day) were kept blind for a later registration. Lap 27's 30 readings are now used and can no longer serve blind.
Lap 15's 14 have not been analysed. The Gauge was never scored against any of them. The file stays out of the repository; anyone can repeat the readings from Formula 1's race highlights (youtube.com/watch?v=t8HpVlineX4, 4:26 to 4:53).

**How.** Leclerc and Hamilton on lap 27. The corner names on screen line the video up with both cars' telemetry (median offset 252.4 s, single labels 252.0 to 254.7). 100% is taken as the 4 MJ window of C5.2.9.
From turn 2 to just before turn 4 (6 s, 80 to 172 km/h, almost no braking) the energy gained is compared with the most a 350 kW motor could store from slowing the car, and with the model's laps between the same two places
(scripts/broadcast_corners.py, results/broadcast_corners.json).

| | Leclerc | Hamilton |
| --- | --- | --- |
| Battery on screen | 39 to 72% | 46 to 72% |
| Energy gained | 1.32 MJ (220 kW) | 1.04 MJ (173 kW) |
| The most from braking, however the video is lined up | 0.06 to 0.16 MJ | 0.06 to 0.18 MJ |
| Model, qualifying corners | 0.71 MJ | 0.73 MJ |
| Model, all race inputs | 0.58 MJ | 0.58 MJ |

**What it says.** Most of this charge came from the engine: real cars do charge hard with the engine in slow corners. And the model charges *less* there than they do, with the old inputs and more so with the new ones. That contradicts my explanation of the Japan miss
in the last entry ("real cars may do so much less"), at least at these corners. The model gets its energy elsewhere on the lap, on the straight among other places.

**What it does not say.** Two cars, one lap, one circuit, in a fight with Overtake shown active, percentages rounded to 1 (0.04 MJ), and an assumed scale. It is not enough to set a number in the model, so none is set.

One more suspect was checked and is not it: fuel. Charging in corners is free in the model but burns fuel in a real car. At Barcelona and Austria the model's laps would burn about 67 to 74 kg over a race at 48% engine efficiency (assumed), close to the 70 kg Formula 1 names as its aim for 2026.

## 2026-12-25 (morning): findings 8 and 9 solved again under the power-cut rule with the corrected solver, LG1 to LG5 fixed before the run

Findings 8 and 9 still rest on laps that break C5.12.6-7. The first repeat (PF1 to PF5, 2026-12-23) could not be judged: 4 of 36 laps missed the convergence check, and its penalty distorted laps. The solver is corrected since 2026-12-24. Now the same 18 circuits, original car, race limits,
250 and 350 kW, half-full battery, with the power-cut rule and the electrical limits of C5.2.7 and C5.2.8, on two or three grids that must agree (`scripts/legal_calendar.py`, on GitHub's runners from the branch legal-1).
- LG1: 34 or more of 36 laps pass the solver's checks, and none breaks the rule.
- LG2: super-clipping stores more energy under 350 kW at 15 or more of 18 circuits (C1's count when published).
- LG3: the lap under 350 kW is never slower by more than 0.02 s, at 17 or more of 18 (C3; one lap spare for a failed solve).
- LG4: clip or not is called right at 13 or more of the 16 races of finding 8.
- LG5: Spearman between model and real speed loss is 0.6 or more over those races.
A circuit with a failed lap counts as a miss. Judged once by `scripts/legal_calendar.py judge`.

What is already known, so these are not blind: the PF run printed 17 and 18 for C1 and C3, 13 calls and a Spearman of 0.68. Of the 36 laps, the one under the race's own limit was already solved with this solver at 14 circuits (the qualifying-corner laps in the last entries), where two calls are wrong, Barcelona and Bahrain; at the Netherlands no lap was found. The other
limit's laps are new. The size of the speed loss is not predicted: it was about twice too large there and will be again.
Whatever comes back, findings 8 and 9 get these numbers beside the published ones, and the known-gap notes on the site are updated.

## 2026-12-25 (midday): the LG run solved one limit twice; LG4 not held, LG5 held, LG1 to LG3 wait for the missing laps

**What went wrong.** `scripts/legal_calendar.py` set the 250 or 350 kW limit on the car and then applied the race's rules, which set the race's own limit again. So both laps of every circuit were solved under the same limit and came out identical, which is how it was noticed.
The first scoring gave C1 at 0 of 18, C3 at 17 of 18 and 34 of 36 laps passing. None of the three says anything about the two limits, and none is recorded as a verdict.
The script also stopped while writing that score (a number type JSON does not accept); only the writing was changed.

**What is still good.** The lap under each race's own limit is right, and LG4 and LG5 use only those laps. They are judged now, by the registered rule:
- **LG4 not held**: 12 of 16 calls right, 13 needed. The three wrong calls are the published ones, Barcelona, Bahrain and Hungary (clips in the model, not in most real laps). The fourth miss is the Netherlands, where the price search found no lap.
- **LG5 held**: Spearman 0.70 over the 15 races with a lap, 0.6 needed.
- Seen, not predicted: where real cars clip, the model's speed loss has a median ratio 1.56 to the real one. It is still too large.

**What happens now.** The limit is set after the race's rules, and a test checks at all 18 circuits that the two laps get different limits. The 17 duplicate laps are deleted (they stay on the branch results-legal-1), and the 18 missing laps, under the limit each race did not use, are solved from the branch legal-2.
LG1, LG2 and LG3 stay exactly as registered this morning and are judged once on the 36 laps. The Netherlands' failed lap still counts as a miss in each.

**Did the same mistake reach a published number?** No. Every other script sets the limit after the rules, or sets the same one. Of 291 pairs of 250 and 350 kW laps in the results folders, 12 have the same speeds: ten at Monaco, one at Hungary and one at Bahrain, where the limit is hardly used.

**Site corrected the same day.** The clipping explorer numbered its seven races 1 to 7 as rounds, so Austria and Belgium read as rounds 6 and 7. They are rounds 8 and 10 of the season. The page now shows the race date; no measurement changes.

## 2026-12-25 (afternoon): LG1 held, LG2 and LG3 not held; the solver was refusing laps that are fine

The 18 missing laps came back (run 51741476991, branch legal-2). The two limits now give different laps at every circuit except Monaco, where no lap super-clips. Judged once on the 36 laps:

| Prediction | Needed | Result |
| --- | --- | --- |
| LG1: laps passing the checks, none illegal | 34 of 36 | 34, none illegal: **held** |
| LG2: super-clipping stores more energy under 350 kW | 15 of 18 circuits | 13: **not held** |
| LG3: the lap under 350 kW is not slower by more than 0.02 s | 17 of 18 circuits | 16: **not held** |
| LG4: clip or not called right (judged at midday) | 13 of 16 races | 12: **not held** |
| LG5: Spearman with the real losses (judged at midday) | 0.6 | 0.70: **held** |

**What the numbers say.** Two circuits have a failed lap, the Netherlands (350 kW) and Barcelona (250 kW), and count as misses. At the 16 circuits with both laps, the 350 kW lap is never slower by more than 0.002 s; it is faster by a median 0.031 s and at most 0.257 s (Italy).
Super-clipping stores more energy at 13 of the 16. The other three are China (0.105 MJ less), Singapore (0.030 MJ less) and Monaco (none at all). So the direction of finding 9 survives the rule, but not with the counts that were set in advance.
Against the published laps, which cut power faster than the rules allow and applied the 350 kW limits at the wheels, the new ones are 0.10 s a lap slower on average without Japan (rebuilt track), from 0.21 s slower to 0.07 s faster (Italy, where the old finish penalty cost more than the rules do).

**Why laps were missed.** The Dutch search was traced price by price. As the price on end charge rises, the best lap jumps from ending 19 kJ short to ending 39.5 kJ over, with nothing in between, while the solver accepted only laps within 5 kJ of level. It kept stepping over the jump and reported no lap.
But a lap that ends with charge to spare is legal, and here it is faster than the lap forced to end level (68.799 against 68.811 s on the first grid). No level lap on the same grid can beat it by more than the price times the spare charge.

**The change.** When every start fails, `solve_restarting` now accepts a lap with spare charge if that product is at most 0.01 s, the precision used elsewhere in this project. Laps found before are untouched, since the old search runs first. The Dutch lap then takes one start: 68.797 s, 36.5 kJ to spare, at most 0.005 s from the best.
The same change is now tried on all six laps still missing, the two above and four of the battery map (Japan at 2.5 MJ, Mexico City at 0.5 and 2.5, Miami at 0.5), from the branch missed-1 (`scripts/missed_laps.py`). **No verdict changes whatever comes back**: LG1 to LG5 and BM1 to BM4 stay as judged, and the completed counts are given beside them.

## 2026-12-25 (evening): all six missed laps found; findings 8, 9 and 14 complete, no verdict changed

Run 51751654084, branch missed-1, `scripts/missed_laps.py`. All six pass the checks on two or three grids and none breaks the power-cut rule.

| Lap | Lap time | Spare charge at the line | At most this far from the best on its grid |
| --- | --- | --- | --- |
| Netherlands, 350 kW, 2 MJ | 68.796 s | 36.5 kJ | 0.005 s |
| Barcelona, 250 kW, 2 MJ | 72.505 s | 44.6 kJ | 0.008 s |
| Japan, 2.5 MJ | 88.516 s | 8.9 kJ | 0.002 s |
| Mexico City, 0.5 MJ | 78.761 s | -1.0 kJ | 0 (level) |
| Mexico City, 2.5 MJ | 77.585 s | 21.8 kJ | 0.006 s |
| Miami, 0.5 MJ | 88.878 s | 10.2 kJ | under 0.001 s |

The entry above gives the Dutch lap as 68.797 s, rounded twice. On the map each of the four lap times lies between those of its neighbours in charge, as it should.

**With them, for information.** The marks were set before the runs and missed because laps were missing; these counts were made after the fault was seen and mended, so they are not passes.
- Finding 9: super-clipping stores more energy under 350 kW at 15 of 18 circuits (LG2 needed 15, judged 13), and the 350 kW lap is never slower by more than 0.002 s, at 18 of 18 (LG3 needed 17, judged 16).
- Finding 8: 13 of 16 calls right (LG4 needed 13, judged 12). The Dutch lap loses 33.2 km/h, against 4.0 in real laps: called right, and far too large.
- Finding 14: all 20 circuits are solved. Every step below 1.5 MJ is visible at all 20. 2.5 and 3 MJ can be told apart at 10, so BM2, which needed 11, would have missed even with a complete map. BM1, BM3 and BM4 would have reached their marks (20, 155 and 20 against 18, 150 and 19).

**What this means.** The faults of the first solver (the ignored rule, limits taken at the wheels, spare charge at the line) are gone from findings 8, 9 and 14, and their directions did not change. What has not improved is the size of the speed loss, still a median 1.6 times too large where real cars clip. That is the model's open problem.

## 2026-12-25 (evening): a second blind battery test, eleven laps, sealed before the battery columns are opened

**Looked for first: a real race car.** One public set of recordings from a Formula Student electric car (github.com/MrAndy5/formula-student-ev-season-analysis, commit 5b6d4b5, MIT) has pack current and voltage. It cannot be used: the GPS never had a fix on the lap and
endurance runs, so there is no speed over the ground, and no weight is published for that car. Only file names, column names, times, GPS and motor speed were read. Nothing suitable was found on Zenodo or for the Roborace cars either.

**What is used.** A second Track Mode recording by the same owner as the first (github.com/adrianco/rs-tesla-telemetry, commit 885cb6d, `example/`, file SHA-256 815ed13b...a75dc33): a 2020 Model 3 Performance at Laguna Seca on 12 June 2020, driver alone, dry. Laps 1 to 11 are complete; lap 0 leaves the
pits and lap 12 returns to them. It is a repeat of the first test, probably on the same car, and not a new kind of car. What it adds is laps: with eleven, EV2 is judged on its 60% mark and EV4, the ranking of laps, applies for the first time.

**Nothing is changed after the first test**, which came out 6.8% low in total: same method, same four numbers (1,928 kg, 0.51 m2, 380 kW, 100 kW), same marks EV1 to EV4 as fixed on 2026-12-23. Measured energy is the time integral of Power Level (kW) over each lap, as before.

**Blind.** `scripts/blind_ev_public.py june ... --seal` reads lap, time, speed, position and throttle only. The two battery columns (SHA-256 of both together 480ec436...f1c341c) have not been opened or printed. The sealed estimate is
results/blind_ev_tesla_june/sealed.json, SHA-256 610ef84469f0af3524e3283ad4a80a0ee11ec4ab6ef96f6f054fb6d75768d7a4: medians from 2.17 to 3.01 kWh a lap.

**Expected.** EV1 and EV3 held, and the estimate low again by about as much, since nothing was corrected. EV4 is open. For information beside EV4: how well a lap's mean speed alone ranks the measured energy, to see whether the physics adds anything.
Scored once, after this entry is public, and recorded whatever it is.

## 2026-12-25 (evening): the second blind battery test, scored once: EV1 to EV4 all held

Scored after commit 9723a4a, which holds the sealed estimate, was public. `scripts/blind_ev_public.py june` repeats it.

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

**What it adds.** The laps are not all alike, 2.02 to 3.05 kWh, while after the slower first lap their mean speeds hardly differ, and the estimate puts them in nearly the right order. Mean speed alone does not (Spearman 0.04). Without the first lap the two are 0.87 and 0.38. So the physics reads something in the speed trace that lap pace does not show.

**What I expected and did not get.** I expected the estimate to be low again. It is high, by 3.8% in total, against 6.8% low in October. So there is no fixed bias to correct, and the two recordings together say about a tenth either way.

**What weakens it.**
- It is the same model of car, the same owner and the same track as the first test. It shows that the result repeats, not that it holds for another car.
- The laps of one session share the same car, tyres and weather, so eleven inside the interval is not eleven independent successes. An 80% interval that catches everything may also be wider than it should be.
- The error drifts, from -1.1% on lap 1 to between +5.7% and +8.6% from lap 5. Over the same laps the strongest charging power rises from 85 to about 137 kW, more than the 100 kW the estimate allows for: a fuller battery accepts less. Seen afterwards, not tested, and the number is not changed.
- The car's two readings do not agree with each other. The power reading adds up to 26.9 kWh over the eleven laps. The charge reading falls by 43.5 points, about 32.7 kWh for a usable pack of about 75 kWh. In October it was 10.2 against about 11.6 kWh. If the charge reading is the right one, the estimate is about 15% low here and not 4% high. The marks were fixed on the power reading, so they stand, but the measured value has an uncertainty as large as the error reported.

## 2026-12-29: a fault in the 2027 race-week job, and a second forecast for 2027 registered (RS1 to RS3)

Written before any 2027 session. The first is testing in Bahrain on 24 February 2027, the first race is Bahrain on 14 March.

**The fault.** The registered protocol of 2026-12-02 builds each circuit from that event's own qualifying. The code did not guarantee it: `scripts/export_tracks.py` keeps a track file that already exists, and all of 2026's are in results/tracks under the event's name.
So a 2027 race named as in 2026 would have been solved on its 2026 track. The worst case is the first: 2026's Bahrain Grand Prix was held at Sepang, and 2027's is at Sakhir. Now each race-week forecast builds its track in a folder of its own (results/raceweek/<year>/<event>/track).
No forecast already made is touched: the 2026 calls were made when no file of that name existed. This makes the code do what was registered; the protocol does not change. A test holds it.

**Why a second forecast.** The model's speed loss is about 1.6 times too large where real cars clip. The one change that brought the typical size close is a race's corner speeds, push and corner charging in place of a qualifying lap's (entry of 2026-12-25), but it missed two of its five marks
and every 2026 race is used up. Only races not yet run can settle it. It is therefore forecast at every 2027 race beside the registered model, which stays the forecast of record and is not altered by it in any way.

**What it is.** `scripts/race_forecast.py`, run by the race-week job after the registered forecast is public. Same track, same event limits, same 2027 car, and the arm called "race" on 2026-12-25 with the solver of finding 14 (electrical limits, power-cut rule).
- Corner speeds: the circuit's own ratio measured in 2026, if the 2027 track has the same shape (correlation of the corner-speed profiles at least 0.8; two different 2026 circuits never pass 0.44), otherwise the median of the 21 measured circuits, 0.922. Bahrain therefore gets the median, not Sepang's.
- Australia, Britain and Qatar had no ratio and are measured today the same way (0.919, 0.872, 0.880); Canada measured again gives its published 0.969. Push stays 10.4 kN. All in configs/race_inputs_2027.json, frozen.
- The power-cut rate is taken from the event's FIA document if it prints one, else 100 kW in 1 s, and the record says which.
- The same lap without charging in corners is stored beside it and not judged: real cars probably lie between the two.
- If no lap passes the solver's checks, or it finishes after the race has started, no second forecast exists for that race, and that is reported.

**Marks, judged once after the last 2027 race**, over the races the registered protocol judges and for which a second forecast was attempted. Fewer than ten: no verdict.
- **RS1**: its mean absolute size error is at most 0.8 of the registered model's (both raw, before calibration), over races where both have a lap. It was 0.67 in 2026, on races whose results were known.
- **RS2**: it calls clip or no clip right at least as often. A race it could not solve counts as wrong.
- **RS3**: its median ratio of forecast to real loss, where real cars clip, is between 0.67 and 1.5.
Only if all three hold does it become the model for 2028. I expect RS1 and RS3 to hold and RS2 to be the hard one: with corner charging the model lost Miami's call in 2026.

**Rehearsal.** Before the season the whole job is run on two real 2026 races with nothing written to predictions/ (`scripts/rehearse_2027.py`, branch rehearse-1). It must give the published forecasts again (Abu Dhabi 25.11 km/h, Mexico City 0.86) and the second model's judged laps (5.9 and 0.0), and must solve with the 2027 car.

## 2026-12-29 (later): the rehearsal, and one thing it caught

Run 52554311430 (branch rehearse-1; files on results-rehearse-1), the 2027 job on two real 2026 races with tracks built afresh from their qualifying.

| | Should give | Gave |
| --- | --- | --- |
| Registered forecast, Abu Dhabi | 25.11 km/h, chance 0.92 | 25.11, 0.92 |
| Registered forecast, Mexico City | 0.86 km/h | 0.86 |
| Second forecast, 2026 car, Mexico City | 0.0 km/h | 0.0 |
| Second forecast, 2026 car, Abu Dhabi | 5.88 km/h | **6.12** |
| 2027 car, both races, with and without charging in corners | a lap | a lap, all four |

The tracks came out the same as the stored ones. The slower race took 47 minutes with twice the solves of a real weekend; the job may run for five hours.

**The one that differed.** The new script accepted a lap with spare charge at the first try, where the registration says "the solver of finding 14", which looks for a level lap from every start first and takes spare charge only as a last resort.
The lap was 0.011 s slower and lost 0.24 km/h more. The script now searches in the registered order and gives 5.88 km/h (86.110 s, as judged). RS1 to RS3 and all inputs are unchanged. The step that writes the second forecast is now tested as well: never before the registered one, never after the start, never twice.

This shows that the job runs and repeats its own numbers. It says nothing about whether either forecast will be right in 2027.

**Rehearsed again on the final code** (run 52567017495, branch rehearse-2, commit 626dd74): all four numbers repeat, 25.11 and 0.86 km/h for the registered forecast, 5.88 and 0.0 for the second, and every lap with the 2027 car solves. The slower race took 43 minutes.

## 2026-12-30: the open dataset's text corrected, and the three later races added

Every number in `results/dataset` was recomputed from its laps before a new version goes to Kaggle; all agree. The text did not:

- The title said "every race". The data covers 16 races of 23, now 19. The card names the four that are missing and why.
- The card gave the lap filter as "within 7% of the race's median lap time". The code keeps laps up to 7% slower than **the driver's own** median and has no lower limit, and laps are re-cut at the slowest corner, so `lap_time_s` is not the official lap time.
- Because there is no lower limit, 22 of 9,527 rows are too short to be whole laps (Mexico City 15, Dutch 5, China 1, Monaco 1). Without them no race's clip share moves by more than 0.001, and no median or verdict changes. The published rows stay as they are.
- The card now says that the model's calls in `races.csv` were calculated after the races, that its speed losses are often too large, that they leave out the FIA's power-cut rule, and that Japan's comes from the short track.

`late_laps.csv` is new: Mexico City, Las Vegas and Abu Dhabi, 1,509 laps, same measurement. `races.csv`, `laps.csv`, `teams.csv` and `forecasts.csv` are unchanged. No finding changes.

## 2026-12-30 (later): real twins, a test of finding 1 on real hybrid cars, registered before 22 of 27 cars are opened

**Why.** Finding 1 says that speed does not give away the battery of a car with two power sources. It has been shown on simulated cars only, and the two real-battery tests (finding 15) used an electric car, where nothing is hidden. The Vehicle Energy Dataset
(Oh, LeBlanc and Peng, University of Michigan, [github.com/gsoh/VED](https://github.com/gsoh/VED), commit 6baa496, Apache 2.0) holds 24 plug-in hybrids and 3 electric cars in ordinary traffic in 2017 and 2018, with position, speed, engine speed and high-voltage battery current. The same car drives the same roads many times, now on the battery alone, now with its engine.
No earlier use of this data for this question was found.

**Method** (`src/erslens/twins.py`, `scripts/twins_ved.py`). A *twin* is a pair of 500 m stretches by one car on two trips: every one of 11 points within 30 m, speed within 5 km/h (rms), air temperature within 5 °C. Each stretch takes the twin closest in speed. Pairs are chosen without any battery column and without engine speed. Then the battery energy per km is compared.
*Explained* is 1 minus half the mean squared difference between twins over the variance: the share of the battery's variation that speed, road and weather could explain at this closeness of match. Battery-only driving is the control: it shows what the matching itself loses.

**Development.** Five cars, the lowest number of each kind with at least 50 trips (10, 11, 398, 457, 537), were open while this was built: explained 0.94 on battery alone (1,408 pairs), 0.10 where the engine ran at any time in either twin (558), and 0.84 where it ran for the same share of both, within 0.1 (76). Matching distance, gap handling and the third group were settled on them.

**Sealed.** 13,753 pairs of 20 of the other 22 cars (two have none), `results/twins_ved/pairs.csv`, SHA-256 `7983edcc57f1efdc845acfeeda387f644227fabe352f59745d3277800e33f551`. For those cars only which channels are recorded, and when the engine ran, has been looked at.

**Predictions**, judged once, each car counted once (median over cars with at least 20 pairs of the kind, 10 for RT5; at least 5 cars, or not judged):

- **RT1**: on battery alone, speed explains at least 0.85.
- **RT2**: where the engine is used, it explains at most 0.30.
- **RT3**: in at least 90% of cars, twins differ more once the engine is used (median difference).
- **RT4**: they differ at least 3 times as much.
- **RT5**: where the engine ran for the same share of both twins, speed explains at least 0.70 again: what is missing is the choice of when to use the engine, not a better sensor.

RT1 to RT4 I expect to hold. RT5 rests on 76 pairs and is the uncertain one.

**What it cannot show.** These are road cars whose engine may switch off; a Formula 1 engine runs all lap and its battery works far harder. A twin matches the stretch, not the trip before it, so a method that follows the charge over a whole trip could know more. It tests the principle, not any Formula 1 number.

## 2026-12-30 (evening): real twins, judged once

The pairs and RT1-RT5 were pushed as commit 142c38c at 18:41 IST; the battery data of the 22 test cars was opened after that.

| | Needed | Result | |
| --- | --- | --- | --- |
| RT1, battery alone | at least 0.85 | 0.917 (12 cars) | held |
| RT2, engine used | at most 0.30 | 0.128 (12 cars) | held |
| RT3, cars whose twins differ more with the engine | at least 90% | 100% (10 cars) | held |
| RT4, how many times more | at least 3 | 4.0 (10 cars) | held |
| RT5, same engine share | at least 0.70 | 0.545 (9 cars) | **not held** |

**A fault in the scoring, changed after the first run.** Car 449 lacks some battery readings, and one missing value blanked its score. Its 16 pairs without a reading are now left out: RT1 0.915, RT2 0.130, the rest unchanged, no verdict changes. The published numbers are these.

**Looked at afterwards, not predicted.** Engine running all the way in both twins: 0.27 (8 cars, -0.40 to 0.84). Pairs within 3 km/h: 0.93, 0.00, 0.49. Stretches of 1 km: 0.92 (8 cars), 0.19 (7) and 0.70 for RT5 (6). Every pair of a hybrid, engine used or not, as an outsider would meet them: 0.53 (16 cars).
RT5 was expected from 76 pairs of two cars. Those two were easier than most: knowing how long an engine runs does not say how hard it works.
