# Independent N32 diffusion replication

| Fresh primary result | Physical nu4 RMSE (×10⁻⁶) |
| --- | ---: |
| Phase-only calibration | 46.758 |
| Full calibration | 51.486 |
| Phase-only minus full | **−4.728** |
| Paired 95% percentile interval | **[−7.460, −1.948]** |

**The observed variance reduction outweighed the squared-bias cost.**
Phase-only lowered the fresh point RMSE by 9.2% under the tested field,
noise and design. The paired interval is below zero. The fixed run
completed with 80 attempted A and 80 attempted C IDs. The estimate
conditions on the **79 common A IDs** with successful fits and uses
all **80 C IDs**.

## MSE decomposition on the paired grid

| Empirical component (×10⁻¹⁰ in squared physical nu4 units) | Phase-only | Full | Phase-only minus full |
| --- | ---: | ---: | ---: |
| Population variance of physical errors | 19.846 | 25.720 | −5.874 |
| Squared signed bias | 2.018 | 0.789 | +1.229 |
| MSE | 21.863 | 26.509 | −4.645 |

Each variance uses the population denominator on the same 6,320 cells
per arm. The signed mean errors were +14.204 × 10⁻⁶ for phase-only and
+8.882 × 10⁻⁶ for full. The difference closes at the displayed
precision: −5.874 + 1.229 = −4.645. In physical squared units the
unrounded closure residual was 2.07 × 10⁻²⁵. The decomposition is
empirical and combines the variation in the two crossed inputs.

## Secondary comparisons with M1

| Endpoint and units | Phase-only RMSE | M1 RMSE | Phase-only minus M1 |
| --- | ---: | ---: | ---: |
| Physical nu4 (×10⁻⁶) | 46.758 | 46.236 | +0.522 |
| Velocity v (×10⁻³) | 1.5714 | 2.8374 | −1.2660 |

These are descriptive point comparisons. Phase-only had a small point
diffusion cost relative to M1 and lower point velocity RMSE. Each M1
fit was executed once and reused by C ID.

## Sample accounting and optimizer diagnostics

| Diagnostic | Phase-only | Full |
| --- | ---: | ---: |
| Accepted A datasets / attempted | 80/80 | 79/80 |
| Failed calibration starts / attempted | 0/400 | 1/480 |
| Calibration starts continued to 4000 updates | 7 | 7 |
| Converged calibration starts at bound | 0 | 0 |
| Accepted pairs at bound | 0 | 0 |
| C fits attempted | 6,400 | 6,320 |
| Failed C fits | 0 | 0 |
| Converged C fits at bound | 0 | 0 |
| C cells withheld due to rejected A | 0 | 80 |
| Converged C cells excluded from the primary pairing | 80 | 0 |
| C cells contributing to the primary estimate | 6,320 | 6,320 |

Attempted A IDs were 51000–51079. Full calibration rejected A ID 51006
because the (1,1) start ended at a projected KKT residual of 1.471e−6
after 4,000 updates, above the original 1e−7 threshold. Its five other
starts converged. The predeclared all-start rule removed this row from
both arms, leaving the common A IDs 51000–51005 and 51007–51079. The
80 successful phase-only fits on that row were retained in the record.
All 80 C IDs (52000–52079) were used. M1 had zero failures and zero
bound endpoints. No IDs were replaced.

## Earlier studies

The table is historical context. None of these observations enter the
independent replication or its interval. RMSEs, differences and intervals
are in units of 10⁻⁶ of physical nu4.

| Earlier comparison at 0.5% A noise | A × C | Phase-only | Full | Phase minus full | Descriptive 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial two-coefficient pilot | 30 × 20 | — | 41.980 | — | — |
| Phase-only diagnostic on archived pilot arrays | 30 × 20 | 33.131 | 41.980 | −8.849 | [−15.209, −3.075] |
| Earlier phase-only fresh cohort | 30 × 20 | 48.651 | 53.088 | −4.438 | [−10.447, +1.678] |
| Post hoc crossings, pooled | 60 × 40 | 41.618 | 47.721 | −6.103 | [−10.651, −1.786] |

The initial pilot did not fit a phase-only arm. The archived phase-only
diagnostic reused its arrays. The post hoc pooling reused both prior
cohorts. See the [initial pilot](../calibration_noise_pilot/report.md),
[phase-only study](../phase_only_calibration/report.md), and
[crossed diagnostic](../crossed_cohort_diagnostic/report.md).

## Protocol and reproduction

The [protocol](protocol.md), [seed lists](protocol.json), and audit were
committed at `2b43dd9593110c6fbf198de3fab6916e6665104c` before data
generation. It found zero collisions against 1,444 distinct prior seed
integers across 25 archived JSON files and the reviewed source-only
seeds. The run reused PR #3's field A and C definitions, known physics,
masks, noise conventions and optimizer. Each realized C array was shared
across arms. The paired interval used 10,000 bootstrap draws of whole A
and C IDs sampled independently, with the same draws for both arms.

From the repository root with the project's dependencies installed,
choose a new output directory:

```sh
JAX_PLATFORMS=cpu python -m followups.independent_diffusion_replication.run \
  --output-dir /tmp/independent-diffusion-reproduction
JAX_PLATFORMS=cpu python -m pytest -q
```

The [summary](results/summary.json) contains the full-precision metrics,
common and excluded IDs, and per-arm counts.
[Inputs, calibration and M1](results/inputs_calibration_m1.json.gz)
contains the A and C arrays, all calibration starts, and M1 endpoints.
[Phase-only fits](results/phase-only.jsonl.gz) and [full fits](results/full.jsonl.gz)
are gzip-compressed JSON Lines, one A row per record with all its
downstream endpoints and diagnostics. Read with `gzip -dc`.

This run used float64 CPU execution, Python 3.10.8, JAX/jaxlib 0.6.2,
and NumPy 2.2.6 on macOS 14.7.4 arm64. It took 334.85 s. An independent
check reproduced the MSE components and interval using explicit resample
indices, and verified observation and fit pairing. All **124 offline
tests** passed in 40.22 s, all **63 scientific hashes** matched v1.0,
and all **23 parent study files** matched the declared base.
