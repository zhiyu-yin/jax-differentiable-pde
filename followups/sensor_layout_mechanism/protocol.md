# Post hoc sensor-layout mechanism

Use PR #6 at `eab5ee7d139b363b557c9b296a4c7a716edae96a`. Keep its
N=32 field C, truth, layout masks, times, instrument SD, 80 C arrays,
and noisy fits. Use M1 with (1,1), then the 79 accepted A IDs in each of
the phase-only and full arms. A ID 51006 remains excluded. Generate no
additional noise and refit only clean continuum observations, with
the PR #6 forward map, optimizer, start and acceptance checks. This
diagnostic is post hoc and reuses both cohorts in PR #6.

For each layout and coefficient pair, use JAX to differentiate the
16 positive-time discrete predictions in (v, q), where q = log(nu4),
at physical truth. Check both columns with centered differences at a
coordinate step of 1e-5, using relative column L2 error below 1e-7.
Divide observations and the Jacobian by the common instrument SD.
Remove from the whitened q column its projection onto the whitened
v column. Report its norm, the angle of the original columns in
degrees, and the local Gaussian SD nu4 / norm in physical units.

Set the residual to continuum minus discrete at truth. Solve the
two-column whitened least-squares problem with SVD and map the
resulting q shift back to physical nu4 using expm1. Test the residual
sign by recovering both signs of the deterministic (v, q)
perturbation (2e-6, −3e-5) to relative error below 1e-3 in each
coordinate. Compare the prediction with the clean continuum fit
and the archived mean noisy fit. Save per-reading signed projected
sensitivities and contributions to the first-order physical shift.

For each accepted calibration, report the truth-based noise
prediction and the analytic local response around its clean optimum.
At the latter use the exact least-squares Hessian to account for the
nonzero clean residual. Report both the iid Gaussian prediction and
the prediction obtained by mapping the 80 actual noise vectors
through each local response. Use population denominators throughout.
Decompose the archived pooled variance into mean within-A variance
and variance of conditional means. Compare the latter with the
variance of clean optima and account for the covariance with the
mean C-induced shifts. Report unexplained differences for spread and
bias after these comparisons. All summaries use the same 79 × 80
grid and the same 80 C IDs across layouts. No new inferential
intervals are planned.

The smaller finite-difference step exceeded the tolerance for three
joint_E full-calibration q columns. Keep those errors and also check
both columns at step 1e-4 to reduce subtraction roundoff. The same 1e-7
tolerance applies at the coarser step. M1 passed at both steps.
