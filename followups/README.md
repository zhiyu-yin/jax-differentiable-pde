# Calibration noise after v1.0

At **N=32**, with **0.5% calibration noise** on known-physics field A
and **2% observation noise** on held-out field C, the independent
replication measured physical diffusion RMSEs of **46.758** for
phase-only and **51.486** for full calibration, both in units of
10⁻⁶ of ν₄. The paired difference (phase-only minus full) was
**−4.728 × 10⁻⁶**, with a descriptive 95% percentile interval of
**[−7.460, −1.948] × 10⁻⁶**.

Full calibration estimates the damping correction c₆ from noisy A
data. Its fitted value therefore varies across A datasets, and this
variation can carry into the diffusion estimate on C. Phase-only
calibration holds c₆ at its theoretical value of **1** and estimates
only the phase correction c₃. On the common grid, phase-only lowered
the variance of physical ν₄ errors by **5.874 × 10⁻¹⁰** and raised
squared bias by **1.229 × 10⁻¹⁰**, in squared physical ν₄ units. The
variance reduction outweighed the bias cost, lowering MSE by
**4.645 × 10⁻¹⁰** under the tested conditions.

The protocol attempted **80 A × 80 C** IDs. Phase-only accepted all
80 A datasets. Full accepted 79 after one start for A ID **51006**
missed the convergence threshold. That row was excluded from both
arms for the primary comparison. The 80 phase-only fits for that row
remain in the record, and the corresponding full fits were withheld.
The estimate and interval use the resulting **79 × 80 common grid
(6,320 cells per arm)**. Every attempted downstream fit converged.
The interval resamples whole A and C IDs independently, using the same
draws across arms.

**Comparison with M1.** With both corrections fixed at their theoretical
values, M1 gave diffusion RMSE **46.236 × 10⁻⁶**, versus **46.758 × 10⁻⁶**
for phase-only, a small **+0.522 × 10⁻⁶** point cost. Phase-only lowered
velocity RMSE from **2.8374 × 10⁻³** to **1.5714 × 10⁻³**, a point gain
of **1.2660 × 10⁻³**. These are secondary comparisons in the independent
cohort.

## Studies in scientific order

1. **Calibration-noise pilot.** How much does noise in full A calibration
   propagate into held-out diffusion recovery? Relative to frozen M5,
   full recalibration raised point diffusion RMSE by **31.3%** at 0.5%
   A noise and **124.3%** at 2%. The 2% estimate conditions on the
   accepted calibrations. [Report](calibration_noise_pilot/report.md) ·
   [Reproduction command](calibration_noise_pilot/report.md#reproduction-and-validation)
2. **Phase-only comparison.** Does fixing c₆ retain the velocity benefit
   while reducing diffusion error? On the earlier fresh 0.5% cohort,
   phase-only lowered velocity RMSE versus M1, with a paired interval
   below zero. Its diffusion difference versus full was
   **−4.438 × 10⁻⁶** with interval **[−10.447, +1.678] × 10⁻⁶**.
   That earlier diffusion comparison remains unresolved.
   [Report](phase_only_calibration/report.md) ·
   [Reproduction command](phase_only_calibration/report.md#reproduce-and-verify)
3. **Post hoc crossed-cohort diagnostic.** Which input exchange changed
   the observed diffusion contrast more? Swapping C shifted it by
   **+3.943 to +4.530 × 10⁻⁶** at fixed A, more than either A swap.
   The pooled **60 A × 40 C** contrast was **−6.103 × 10⁻⁶**, with a
   descriptive interval of **[−10.651, −1.786] × 10⁻⁶**. This post hoc
   estimate reuses both previously inspected cohorts.
   [Report](crossed_cohort_diagnostic/report.md) ·
   [Reproduction command](crossed_cohort_diagnostic/report.md#reproduction)
4. **Fixed-budget independent replication.** Does phase-only lower
   diffusion RMSE on a new cohort under the same fields and design?
   The 80-by-80 protocol yielded the independent result above, with
   lower RMSE versus full on the common grid and a paired interval
   below zero. [Report](independent_diffusion_replication/report.md) ·
   [Reproduction command](independent_diffusion_replication/report.md#protocol-and-reproduction)
