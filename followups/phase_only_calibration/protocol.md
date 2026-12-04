# Phase-only calibration follow-up protocol

Frozen before fitting either cohort. Base: completed N32 pilot commit
`8931ce8441f5c4951c954fc1b1ccdf5b1ac28193`. The archived pilot and
v1.0 scientific files are read-only references.

## Arms and measurements

Stage 9 M2 and M3 estimate a discrepancy coefficient jointly with
unknown physics on the inverse data and set the other coefficient to
zero. Here calibration uses separate known-physics field A data and sets
the other coefficient to its theoretical value of one. Each selected
pair is frozen before fitting only (v, log nu4) on field C.

| Arm | Pair used on C |
| --- | --- |
| M1 | (1, 1) |
| Phase-only | (c3 estimated on A, 1) |
| Damping-only | (1, c6 estimated on A) |
| Full recalibration | (c3 and c6 jointly estimated on A) |
| Frozen M5 | Original full-precision clean-calibrated pair |

Reuse the pilot's Stage 9 N32 periodic FD/RK4-power propagator, known
A physics v=1 and nu4=0.002, all 32 grid points, and nine times
0, 0.25, ..., 2. Gaussian noise at positive times has SD equal to
the declared fraction of the clean RMS over the 256 positive-time
A entries. The loss is the same normalized squared residual over all
288 observed entries, including the exact initial values. C uses
the same continuum physics, sensors [9, 11, 13, 19, 22, 27, 29, 31],
times [0, 1.75, 2], and iid Gaussian 2% noise relative to the clean
RMS over the 16 positive-time selected observations. Time zero is exact.

First run the archived paired diagnostic at 0%, 0.5% and 2%. Use the
exact saved pilot A arrays (one clean, seeds 11000–11029 and
11100–11129) and C arrays (720–739). Check their hashes. Refit M1
and frozen M5 once across the 20 C arrays and reuse the fits. Replay
full recalibration and verify the saved calibration statuses, selected
coefficients, and C endpoints at each level, including clean full versus
frozen M5. Absolute replay tolerances are 1e−8 for each correction
coefficient and (1e−8, 1e−10) for (v, nu4). Retain the prior pilot's
three rejected 2% calibration records and diagnostics unchanged.

Once the archived replay passes, generate the fresh primary cohort.
Use 30 A datasets with 0.5% noise and seeds **12300–12329**. Use
20 C datasets with 2% noise and seeds **12400–12419**. These streams
are disjoint from each other and from the pilot. Reuse these A and C
arrays across applicable arms. Fit the fixed reference arms once per
fresh C array. This cohort checks replication for the same field,
physics and design. It does not test transfer to a different field.
The clean and 2% levels are archived diagnostics only.

## Optimization, failures and analysis

The two one-dimensional fits use distinct free starting values
[0, 0.5, 1, 1.5, 2], each with the other entry fixed at one. The
optimizer uses the same projected Adam implementation as the pilot,
with the fixed coordinate pinned and removed from the stationarity
residual and endpoint-bound counts. Use [0,2] for every free correction
coordinate, learning rate 0.05, and 2000 steps with one same-state
continuation to 4000 for projected residual at least 1e−7. For each
calibration select minimum loss only if all starts converge
(residual strictly below 1e−7 with finite histories) and coefficient
span across starts is below 1e−4 in each free coordinate. Full
calibration uses the original six starts and identical rules. A free
endpoint within 1e−8 of its bound may converge and is counted separately
from failures. Use the archived downstream start and bounds, same
optimizer and convergence rule in (v, log nu4).

Report attempted and accepted A datasets, failed starts, converged
bound starts and selected bound pairs, C failures, unattempted C cells
from rejected calibration, and C endpoints at a bound by arm. Keep
diagnostics for all attempted endpoints. For comparable RMSE and
paired intervals use the intersection of accepted calibration IDs
with all 20 C fits converged for all three calibrated arms in that
cohort. Report this complete intersection separately from each arm's
acceptance rate. Fixed reference arms use all 20 C IDs. In case a fixed
reference fails, stop and report it. Do not impute missing cells.

On fresh 0.5% data the two primary paired differences are phase-only
minus full in physical nu4 RMSE and phase-only minus M1 in v RMSE.
Also report phase-only minus M1 in nu4 RMSE, phase-only minus full in
v RMSE, and full minus M1 in v RMSE to assess replication of the
velocity signal. Compute the same comparisons descriptively for the
archived levels. RMSE is measured against physical truth (v=1,
nu4=0.002). Negative differences favor the first arm. Use 10,000
percentile bootstrap draws resampling whole common A IDs and whole
C IDs independently. Reuse each C draw across all compared arms
and the archived levels. The deterministic A ID remains fixed.
Use NumPy default_rng seeds 20261210 (archived C), 20261211 (fresh C),
20261212 (archived 0.5% A), 20261213 (archived 2% A), and 20261214
(fresh 0.5% A). Intervals are descriptive 95% intervals without
multiplicity adjustment. An interval spanning zero leaves the
comparison unresolved.
