# Crossed-cohort diagnostic at N32

| A calibration cohort | Archived C | Fresh C |
| --- | ---: | ---: |
| Archived A | −8.849 (saved) | −4.319 (new) |
| Fresh A | −8.381 (new) | −4.438 (saved) |

Each entry is phase-only minus full RMSE for physical nu4, in units
of 10⁻⁶. All comparisons use the full 30 A × 20 C grid for their
block. Negative values favor phase-only. Calibration noise is 0.5%
and C observation noise is 2% throughout.

**Swapping C produced the larger observed change.** Moving from archived
to fresh C increased the contrast by 3.943 to 4.530 × 10⁻⁶, reducing
the apparent diffusion gain from phase-only. Swapping A moved it by
at most 0.468 × 10⁻⁶ in absolute value. The interaction was −0.587 × 10⁻⁶.

| Fresh-minus-archived swap | Fixed cohort | Change in contrast (×10⁻⁶) |
| --- | --- | ---: |
| A | Archived C | +0.468 |
| A | Fresh C | −0.119 |
| C | Archived A | +4.530 |
| C | Fresh A | +3.943 |
| Both | Fresh/fresh minus archived/archived | +4.411 |
| Interaction | C swap at fresh A minus C swap at archived A | −0.587 |

These are changes in the **paired phase-only minus full contrast**.
Both arms were evaluated on each crossed grid. The interaction
quantifies how the C swap depends on the A cohort on this RMSE scale.
With just two previously inspected cohorts, this observation is
insufficient to prioritize additional A or C sampling. The original
fresh-cohort diffusion comparison remains unresolved under its
prespecified analysis.

![The four crossed diffusion RMSE contrasts](results/crossings.png)

## Combined estimate and secondary comparisons

In the combined 60-A × 40-C grid, the phase-only and full RMSEs were
**41.618** and **47.721** × 10⁻⁶. Their difference was **−6.103 × 10⁻⁶**,
with descriptive paired 95% interval **[−10.651, −1.786] × 10⁻⁶**.
Each RMSE was computed from all 2,400 squared errors for that arm
before subtraction. The 10,000 bootstrap draws resampled whole A and C
IDs independently within their original strata, sharing each draw across
arms. Those cells share 60 calibrations and 40 observations. This pooled
estimate reuses both cohorts that motivated the post hoc diagnostic.

| Block | Phase-only nu4 RMSE (×10⁻⁶) | Full nu4 RMSE (×10⁻⁶) | Phase-only − M1 nu4 RMSE (×10⁻⁶) | Phase-only − M1 v RMSE (×10⁻³) |
| --- | ---: | ---: | ---: | ---: |
| Archived A × archived C | 33.131 | 41.980 | +0.446 | −1.2358 |
| Archived A × fresh C | 48.624 | 52.943 | +0.443 | −1.3323 |
| Fresh A × archived C | 33.158 | 41.539 | +0.473 | −1.2646 |
| Fresh A × fresh C | 48.651 | 53.088 | +0.470 | −1.3676 |

The secondary point contrasts show a small diffusion cost against M1
and lower velocity RMSE across these four blocks. They are descriptive.

## Inputs, failures, and verification

The [protocol](protocol.md) was frozen at
`2244ca956dbd51f9a6c499e07cb44faba64653bb` before the two new
blocks were fitted. The parent study is
`7878b96c64bea389172d21e0df5621db3b452254`. Saved observation hashes,
selected coefficient endpoints, and the four disjoint ID sets were
verified. Both saved diagonals reproduced the published rounded
contrasts and matched the stored full-precision RMSEs and contrasts
within the declared 10⁻¹² tolerance. No noise was generated and only
the off-diagonal downstream fits were run.

| Common IDs, inclusive | Archived | Fresh |
| --- | --- | --- |
| A calibration | 11000–11029 | 12300–12329 |
| C observations and saved M1 endpoints | 720–739 | 12400–12419 |

Each new block has 600 fits per arm. All 2,400 new fits converged within
the initial 2,000 updates, with zero failures and zero bound endpoints.
No A or C IDs were excluded. The original calibration and inverse solver
acceptance thresholds were applied throughout.

## Reproduction

From the repository root with the project dependencies installed:

```sh
JAX_PLATFORMS=cpu python -m followups.crossed_cohort_diagnostic.run \
  --output-dir /tmp/crossed-cohort-reproduction
JAX_PLATFORMS=cpu python -m pytest -q
```

The [configuration](results/config.json) records the seed schedules
and input digests. The [new fit records](results/new_fits.json) contain
calibration and observation identities, frozen pairs, physical endpoints,
and convergence diagnostics. The [numeric summary](results/summary.json)
includes all contrasts, common IDs, and the stratified interval.

The run used float64 CPU execution on macOS 14.7.4 arm64, Python 3.10.8,
JAX and jaxlib 0.6.2, and NumPy 2.2.6. The new fits took 55.96 s.
All **124 offline tests** passed in 41.23 s. All **63 v1.0 preservation
hashes** matched, and all **16 files** from the two completed studies
matched the parent commit. An independent check reproduced the pooled
RMSEs and interval using explicit resampled cell indices.
