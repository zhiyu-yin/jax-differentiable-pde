# Frozen N=32 sensor-layout transfer protocol

Start from main at `1ab3b30920858804eaa84f298d44bda060b5693a`. The
[independent replication](../independent_diffusion_replication/report.md)
found 9.2% lower diffusion RMSE with phase-only calibration on
`robust_noise_weighted`. Test whether this advantage transfers to
`joint_E` on the same field C when only sensor positions change. The
concurrent robust layout uses fresh C noise and shares the inherited A
ensemble with both layouts.

## Fixed design and noise

| Archived layout | Zero-based grid indices | Observation times |
| --- | --- | --- |
| robust_noise_weighted | 9, 11, 13, 19, 22, 27, 29, 31 | 0, 1.75, 2 |
| joint_E | 1, 3, 4, 20, 23, 24, 30, 31 | 0, 1.75, 2 |

Verify both records against Stage 8, joint_E also against Stage 7, and the
robust layout against Stage 9. Keep N=32, the Stage 9 continuum field C
and its truth (v=1, nu4=0.002), the discrete RK4 forward map, and the
independent replication's solver and starts. Field A enters through the
saved 0.5%-noise calibration records for A IDs 51000–51079, excluding
51006 as in the parent study because one full-calibration optimizer
start did not converge. Reuse both full-precision coefficient pairs for
each of the 79 common accepted IDs. Run no A calibrations.

Use exactly 80 C IDs, 53000–53079, recorded in [protocol.json](protocol.json).
Check for collisions against prior archived seeds and source-only seed
IDs. For each C ID draw one float64 iid standard-normal array using
JAX's Threefry PRNG, with the C ID as its key, in shape (2, 32). Rows
are the positive times 1.75 and 2 in order. Columns are the physical
grid indices. Multiply by one common absolute SD equal to 0.02 times
the RMS of the clean 16 positive-time values on the robust layout.
Then select each layout's sensor columns and add noise to the clean
observations. Shared indices 31 at both positive times receive the
same draws. Time zero is exact. Record the absolute SD and the
relative SD on both layouts.

## Fits and analysis

For each layout fit phase-only and full calibration, sharing the C
arrays across arms and freezing the coefficients across all C IDs.
Fit only v and log(nu4). Fit M1 once per C ID per layout with c3=c6=1.
Use the inherited projected Adam fit with learning rate 0.05 and
unchanged bounds, 2000 initial updates, and continuation of the same
state to 4000 for finite iterates with projected KKT residual at least
1e-7. Accept finite fits with residual strictly below 1e-7, including
converged fits at a bound. Retain all diagnostics and never replace IDs.
If any phase-only or full fit fails for an A ID, exclude that entire A
row across the two layouts and both arms for the main comparisons,
leaving a common rectangular grid with all 80 C IDs. Report those
exclusions and their conditioning. If any M1 fit fails, restrict M1
comparisons to C IDs where M1 converged on both layouts. M1 failures
do not exclude IDs from the calibration-arm comparison. If a required
common axis is empty, report the corresponding estimate as unavailable.

Compute each RMSE from individual physical squared errors, then form
D(L) = phase-only minus full nu4 RMSE. The primary endpoint is D(joint_E).
Report D(robust_noise_weighted) as a concurrent reference and
D(joint_E) minus D(robust_noise_weighted) as the placement contrast.
Negative D favors phase-only. A negative placement contrast means a
larger phase-only advantage on joint_E. Form descriptive paired 95%
percentile intervals from 10,000 resamples of whole A and C IDs, with
replacement, independently by axis. Use NumPy default_rng with the
frozen seed for each axis, and share both draws across both arms and
both layouts. An interval containing zero leaves the corresponding
comparison unresolved. The intervals characterize variation in the
reused accepted A ensemble and fresh C cohort. They do not constitute
an independent calibration replication.

For interpretation report population error variance, signed bias and
squared bias for each arm and layout. Compute their differences on the
same common cells and check MSE closure. Report physical velocity RMSE
for both arms and point comparisons to M1 for both physical endpoints.
