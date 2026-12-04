# Crossed-cohort diagnostic protocol

Frozen before fitting the off-diagonal blocks. This is a post hoc
diagnostic motivated by two previously inspected cohorts in the N32
phase-only study at commit `7878b96c64bea389172d21e0df5621db3b452254`.
The original fresh-cohort inference remains the result of that study.

## Inputs and fits

Use both 0.5% A calibration cohorts and both 2% C observation cohorts:

| Input | Archived seeds | Fresh seeds |
| --- | --- | --- |
| Known-physics A at 0.5% noise | 11000–11029 | 12300–12329 |
| Held-out C at 2% noise | 720–739 | 12400–12419 |

Check that the four ID sets are unique and disjoint. Verify the exact
saved observation hashes, and verify that each accepted phase-only or
full coefficient record refers to the matching A array and its selected
calibration endpoint. Phase-only fixes c6 at one. Use each saved M1
endpoint only for its corresponding C observation ID and hash.

Recover both diagonal blocks directly from saved physical endpoints.
Check their per-arm RMSEs and contrasts against the parent summary to
absolute 1e−12 in physical units, and the primary published values after
rounding to three decimals in units of 10⁻⁶. Then run the existing
downstream solver only for archived A × fresh C and fresh A × archived
C. Both arms use the same C arrays and estimate only (v, log nu4).
Reuse the parent's start, bounds, float64 RK4-power loss, projected
Adam and same-state 2000 → 4000 step continuation. Use the original
strict projected-residual threshold of 1e−7 and preserve the bound
and convergence diagnostics. No new noise, calibration fits, or M1 fits.

Retain attempted failures in the fitted records. A converged bound
endpoint is admissible and counted separately. To hold A fixed when
exchanging C cohorts, use the same complete A rows across both C
cohorts and arms. If any endpoint in an A row fails, drop that A ID
from both C cohorts for analysis and list the omitted ID and reason.
Check the published diagonal results on the untouched saved grid
before this screen. If a saved M1 endpoint lacks convergence or either
A stratum loses all rows, stop and report the blocker.

## Contrasts and attribution

The primary contrast is phase-only minus full RMSE in physical nu4.
Secondary contrasts are phase-only minus M1 RMSE in nu4 and v.
Use truth v=1 and nu4=0.002. Negative differences favor phase-only.

Let D(A,C) denote the primary contrast. Swaps are fresh minus archived
at a fixed other cohort. Report all four conditional swap effects,
the fresh/fresh minus archived/archived diagonal change, and
D(fresh,fresh) − D(archived,fresh) − D(fresh,archived) + D(archived,archived).
This difference-in-differences describes interaction on the RMSE-contrast
scale. Compare observed magnitudes across swaps and interaction. Report
these comparisons as descriptive, conditional on the two chosen cohorts.

For the combined result, concatenate all retained cells in the
60-A × 40-C grid, calculate each arm's RMSE from its physical squared
errors, then subtract. Never average the block RMSEs or their differences.
Use 10,000 descriptive percentile bootstrap draws of whole A IDs and
whole C IDs independently, resampling within each original cohort.
Use NumPy default_rng seeds 20261221 and 20261222 for archived and
fresh A, and 20261223 and 20261224 for archived and fresh C. Keep
each stratum's ID count fixed, share its draws across arms and paired
blocks, and weight IDs by their contribution to the pooled grid.
Report the 2.5% and 97.5% quantiles for the combined primary contrast.
The combined estimate reuses both cohorts that motivated the diagnostic.
The 2,400 cells share 60 calibrations and 40 observations and are not
independent validation replicates. No formal inference on the swap
effects or sampling priority is planned.
