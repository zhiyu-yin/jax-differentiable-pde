# Protocol for the N32 calibration-noise pilot

Frozen before generating or inspecting any noisy calibration outcomes. Base
commit `93d0feeae8f01709e2fe416a3a492eb92dc590c0` is remote main. The
reference is the frozen Stage 9 archive at v1.0. Stage 10's uncertainty
results condition on fixed M5 coefficients. This pilot studies finite
measurement precision in a separate known-physics calibration.

## Calibration and downstream data

- Reuse the Stage 9 N32 contexts, float64 periodic FD symbols and RK4-power
  propagator with 1024 steps over [0, 2]. Field A has known `v=1` and
  `nu4=0.002`. The calibration grid is all 32 points at nine times
  `0, 0.25, ..., 2`. The Gaussian standard deviation is the declared noise
  fraction times the clean RMS over 256 positive-time values (8 times × 32
  points, including all signs and zeros). Noise is iid across those entries.
  The 32 initial values remain exact. The Stage 9 calibration objective
  includes **all 288** observed entries: mean squared residual divided by
  mean squared observed value plus `1e-12`.
- Fit one clean dataset and 30 datasets per nonzero level. Use independent
  JAX keys with integer seeds 11000–11029 for 0.5% and 11100–11129 for 2%.
  Calibration and downstream streams use disjoint seeds. Do not reuse the
  same Gaussian draws across calibration levels.
- Use the archived 20 observation arrays for continuum field C at
  `v=1, nu4=0.002`, seeds 720–739. The frozen moderate design uses sensors
  `[9, 11, 13, 19, 22, 27, 29, 31]` at `[0, 1.75, 2]`. Its independent
  iid Gaussian noise is 2% of the clean RMS of the 16 positive-time
  observations per array. Keep time zero exact. Use the same all-entry
  normalized loss as Stage 9. Verify the saved hashes and confirm arrays
  regenerated from those seeds agree with the archive to absolute
  `1e-12`. Fit the stored arrays to preserve exact cross-arm pairing.
- Fit M1 with `(1,1)` and frozen M5 with the full-precision archived pair
  once per C array. Cross each accepted calibration pair with all 20 C
  arrays as recalibrated M5. No C array enters calibration. Downstream
  solves fit only `(v, log(nu4))`.

## Optimization and controls

Use archived projected Adam (`lr=0.05`, betas `0.9/0.999`, epsilon
`1e-8`), 2000 steps and one same-state continuation to 4000 when the
projected residual is at least `1e-7`. A passing endpoint is finite with
projected residual strictly below `1e-7`. Calibration uses the original
six starts `[[0,0],[0.5,0.5],[1,1],[1.5,1.5],[0,2],[2,0]]` on
`[0,2]^2`. It selects minimum loss only if all starts pass and maximum
coordinate range across starts is below `1e-4`. Downstream uses the
archived start `(0.9, log(0.0015))` and archived bounds
`v in [0.5,1.5], nu4 in [1e-4,0.02]`. A passing endpoint within `1e-8`
of a bound is a converged bound hit. Retain every attempted endpoint and
initial/final residual, loss, step count, and proposal and bound counts.
Mark nonfinite and nonstationary endpoints as failures, never as bound
successes. Starts on the same data form one calibration replicate.

Before any noisy calibration fits, require clean coefficients to agree
with the archived full-precision pair to absolute `1e-8` in each
coordinate. Require each re-fit Stage 9 baseline endpoint and each
zero-noise recalibrated endpoint versus frozen M5 to agree to absolute
`1e-8` in v and `1e-10` in nu4, with all controls converged. Also check
baseline mean absolute relative errors against their full-precision
archived values to absolute `5e-8` in fractional units. These are
reproduction tolerances. The optimizer acceptance rules are unchanged.

After controls, time a feasibility batch with one extra A dataset per
nonzero level (seeds 11900 and 11901) and two C arrays per accepted extra
calibration. These calibration outcomes are excluded from production and
their values do not inform the protocol. Record the timing including JIT
if needed. Then complete the declared 30 × 20 design per nonzero level.

## Endpoints, failures, and uncertainty

The primary endpoint is physical nu4, with secondary v. For each arm
report signed bias, population SD over the empirical distribution of
inputs, RMSE (physical units), and mean absolute relative error (percent)
against physical truth. The archived 1.3105% and 1.2582% are mean absolute
relative errors. Compute and report their RMSEs separately. For calibration
coefficients report means, sample SDs, ranges, correlation and a joint
scatter plot. Count both failed optimizer starts and failed calibration
datasets (including multistart disagreement). Count downstream attempted
failures and unattempted cells from rejected calibrations separately.

Use the complete calibration rows for metrics and the crossed bootstrap.
If any downstream cell in a row fails, retain its diagnostics and exclude
that entire row from crossed summaries. Report loss of rows and treat
inference as conditional on the retained set. Never count the 600 cells
as independent. Report effective calibration and C counts by level.
Describe the dispersion induced by calibration as the square root of the
mean, over C IDs, of the empirical variance across calibration IDs at
fixed C. Report the analogous C dispersion at fixed calibration and the
RMS shift from frozen M5 on paired cells. The conditional dispersions can
both contain interaction variation and are not additive.

For each level estimate recalibrated-minus-M1 and recalibrated-minus-frozen
M5 differences in physical nu4 RMSE, including relative point changes.
Use 10,000 percentile bootstrap resamples of entire calibration IDs and
entire C IDs independently. Reuse the same C resample across arms and
levels. At 0% the single deterministic calibration row is fixed. Use
NumPy default_rng with seed 20261203 for C resampling and 20261204 and
20261205 for the two calibration levels. Report descriptive 95% intervals
without multiplicity adjustment. Admit an inconclusive comparison when
its interval includes zero. Restrict interpretation to the tested settings
and the Stage 9 held-out ensemble. No broad coverage or real-data
calibration claim is intended.
