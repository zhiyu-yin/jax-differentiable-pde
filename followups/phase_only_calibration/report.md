# Phase-only calibration on independent N32 data

Fresh cohort at 0.5% calibration noise, with 30 A IDs and 20 C IDs.

| Primary endpoint | Difference | Point | Paired 95% interval | Result |
| --- | --- | --- | --- | --- |
| nu4 | phase-only − full | -4.438 | [-10.447, +1.678] | unresolved |
| v | phase-only − M1 | -1.3676 | [-1.6936, -0.9483] | lower RMSE |

Differences are in units of 10⁻⁶ for nu4 and 10⁻³ for v. Negative
differences favor the first arm.

Phase-only calibration reduced velocity RMSE from 2.9643 to 1.5967
× 10⁻³ relative to M1, a 46% reduction. The original full-calibration
velocity signal also replicated on fresh noise. Phase-only's point
diffusion RMSE was 8.4% lower than full recalibration, but the fresh
interval includes zero. Its point diffusion RMSE was 1.0% higher than
M1, with an interval spanning gains and costs. The small point velocity
cost relative to full was also unresolved. This is evidence of a
velocity gain against M1 under the tested protocol, with the diffusion
tradeoff still uncertain in the fresh cohort.

![Fresh-cohort paired RMSE differences for diffusion and velocity](results/comparison.png)

## Controls and design

The [frozen protocol](protocol.md) preceded fitting at commit
`c9f3482741887d49c27f4f958178e1b4e899cd4b`. The base is the completed
pilot at `8931ce8441f5c4951c954fc1b1ccdf5b1ac28193`. Stage 9's M2/M3
jointly estimate an extra correction alongside unknown physical
parameters on the inverse data and fix the unused correction at zero.
Here a single free correction is fitted on known-physics A with the
other pinned at one. The pair is then held fixed while only (v, log nu4)
are estimated on C.

The archived diagnostic used the exact saved A arrays at 0%, 0.5%, and
2%, and the saved C arrays from seeds 720–739. The archive replay
matched both reference arms, selected full-calibration coefficients,
and all attempted full-arm C endpoints exactly. All optimizer-start
convergence statuses matched the old full arm, including each of the
three 2% rejections. Clean full calibration and frozen M5 gave identical
C endpoints. The replay kept the prior optimizer and convergence gate.
The scalar arms each used five distinct free starts. The pinned
coordinate contributes neither to the projected residual nor the
free-coordinate bound counts.

The fresh run used A seeds 12300–12329 at 0.5% noise and C seeds
12400–12419 at 2% noise. The streams are independent of each other and
of the pilot. The RMS, masks, times, and exact time-zero convention are
specified in the protocol. This is replication on new noise for the same
fields and design.

## RMSE by arm

Each entry is nu4 / v RMSE, in units of 10⁻⁶ / 10⁻³. Calibration arms
use the common A intersection with complete converged C fits. Both fixed
reference arms use the same 20 C observations per cohort.

| Cohort | Common A × C IDs | M1 | frozen M5 | phase-only | damping-only | full |
| --- | --- | --- | --- | --- | --- | --- |
| archived 0% | 1 × 20 | 32.685 / 2.9723 | 31.984 / 1.7008 | 33.137 / 1.7057 | 32.261 / 2.9559 | 31.984 / 1.7008 |
| archived 0.5% | 30 × 20 | 32.685 / 2.9723 | 31.984 / 1.7008 | 33.131 / 1.7365 | 42.588 / 2.9495 | 41.980 / 1.7308 |
| archived 2% | 25 × 20 | 32.685 / 2.9723 | 31.984 / 1.7008 | 33.206 / 1.9876 | 74.184 / 2.9556 | 73.835 / 1.9962 |
| fresh 0.5% | 30 × 20 | 48.180 / 2.9643 | 46.198 / 1.5910 | 48.651 / 1.5967 | 52.890 / 2.9448 | 53.088 / 1.5901 |

At archived 0.5% and 2%, phase-only had lower diffusion RMSE than full
with paired intervals below zero. Damping-only had point diffusion RMSE
similar to full calibration and point velocity RMSE similar to M1 in
both noisy archived cohorts and the fresh cohort. The clean control
recovers the original result for full. The stress-test full RMSE is
73.835 on the common 25 A IDs, versus 71.749 on its own 27 accepted IDs in
the original pilot. These summaries use different calibration subsets.

## Paired comparisons

The 95% percentile intervals use 10,000 whole-ID bootstrap draws,
resampling A IDs and C IDs independently and sharing the C draw across
arms. Calibration IDs in the clean case are fixed. A × C cells
share their inputs. The intervals are descriptive, with no multiplicity
adjustment or claim of equivalence when they include zero.

| Cohort | Endpoint | Difference | Point | Paired 95% interval | Result |
| --- | --- | --- | --- | --- | --- |
| archived 0% | nu4 | phase-only − full | +1.153 | [-2.496, +4.953] | unresolved |
| archived 0% | v | phase-only − M1 | -1.2667 | [-1.6594, -0.7632] | lower RMSE |
| archived 0% | nu4 | phase-only − M1 | +0.451 | [-0.599, +1.471] | unresolved |
| archived 0% | v | phase-only − full | +0.0049 | [-0.0022, +0.0111] | unresolved |
| archived 0% | v | full − M1 | -1.2716 | [-1.6708, -0.7611] | lower RMSE |
| archived 0.5% | nu4 | phase-only − full | -8.849 | [-15.209, -3.075] | lower RMSE |
| archived 0.5% | v | phase-only − M1 | -1.2358 | [-1.6206, -0.7416] | lower RMSE |
| archived 0.5% | nu4 | phase-only − M1 | +0.446 | [-0.584, +1.448] | unresolved |
| archived 0.5% | v | phase-only − full | +0.0058 | [-0.0053, +0.0201] | unresolved |
| archived 0.5% | v | full − M1 | -1.2416 | [-1.6344, -0.7382] | lower RMSE |
| archived 2% | nu4 | phase-only − full | -40.629 | [-57.722, -24.014] | lower RMSE |
| archived 2% | v | phase-only − M1 | -0.9847 | [-1.5078, -0.4144] | lower RMSE |
| archived 2% | nu4 | phase-only − M1 | +0.521 | [-0.601, +1.653] | unresolved |
| archived 2% | v | phase-only − full | -0.0085 | [-0.0388, +0.0263] | unresolved |
| archived 2% | v | full − M1 | -0.9762 | [-1.5075, -0.3929] | lower RMSE |
| fresh 0.5% | nu4 | phase-only − full | -4.438 | [-10.447, +1.678] | unresolved |
| fresh 0.5% | v | phase-only − M1 | -1.3676 | [-1.6936, -0.9483] | lower RMSE |
| fresh 0.5% | nu4 | phase-only − M1 | +0.470 | [-0.436, +1.152] | unresolved |
| fresh 0.5% | v | phase-only − full | +0.0067 | [-0.0029, +0.0189] | unresolved |
| fresh 0.5% | v | full − M1 | -1.3743 | [-1.7058, -0.9483] | lower RMSE |

## Calibration acceptance and optimizer diagnostics

| Cohort | Arm | Accepted A datasets | Failed A starts | A start disagreement | Converged A starts at bound | Selected A pairs at bound | Withheld C cells | Failed / attempted C fits | Converged C fits at bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| archived 0% | phase-only | 1/1 (100%) | 0/5 | 0 | 0 | 0 | 0 | 0/20 | 0 |
| archived 0% | damping-only | 1/1 (100%) | 0/5 | 0 | 0 | 0 | 0 | 0/20 | 0 |
| archived 0% | full | 1/1 (100%) | 0/6 | 0 | 0 | 0 | 0 | 0/20 | 0 |
| archived 0.5% | phase-only | 30/30 (100%) | 0/150 | 0 | 0 | 0 | 0 | 0/600 | 0 |
| archived 0.5% | damping-only | 30/30 (100%) | 0/150 | 0 | 0 | 0 | 0 | 0/600 | 0 |
| archived 0.5% | full | 30/30 (100%) | 0/180 | 0 | 0 | 0 | 0 | 0/600 | 0 |
| archived 2% | phase-only | 27/30 (90%) | 3/150 | 0 | 0 | 0 | 60 | 0/540 | 0 |
| archived 2% | damping-only | 30/30 (100%) | 0/150 | 0 | 10 | 2 | 0 | 0/600 | 0 |
| archived 2% | full | 27/30 (90%) | 3/180 | 0 | 12 | 2 | 60 | 0/540 | 0 |
| fresh 0.5% | phase-only | 30/30 (100%) | 0/150 | 0 | 0 | 0 | 0 | 0/600 | 0 |
| fresh 0.5% | damping-only | 30/30 (100%) | 0/150 | 0 | 0 | 0 | 0 | 0/600 | 0 |
| fresh 0.5% | full | 30/30 (100%) | 0/180 | 0 | 0 | 0 | 0 | 0/600 | 0 |

At archived 2%, the union of the rejected IDs excludes five calibrations
from the common analysis. Phase-only rejected 11112, 11116, and 11117.
Full rejected 11112, 11113, and 11114. This leaves 25 × 20 common cells.
The original full-arm rejected records and diagnostics are retained
verbatim in the parent pilot and copied into the new fit record for
comparison. Fixed references have no calibration attempts. For each
reference there were zero downstream failures and zero bound endpoints
among 20 fits on each of the archived and fresh C streams.

## Reproduce and verify

Run from the repository root with the existing project dependencies.
The run used float64 CPU execution on macOS 14.7.4 arm64, Python 3.10.8,
JAX/jaxlib 0.6.2 and NumPy 2.2.6.

```sh
JAX_PLATFORMS=cpu python -m followups.phase_only_calibration.run \
  --output-dir /tmp/phase-only-calibration-reproduction
JAX_PLATFORMS=cpu python -m pytest -q
```

The [configuration](results/config.json) records seed schedules and the
protocol and archive digests. The [fit record](results/fits.json) stores
the actual A and C arrays, every attempted optimizer endpoint, paired
IDs, historical diagnostics, and replay checks. The [summary](results/summary.json)
contains physical metrics and intervals. Archived replay completed
before generating the fresh arrays.

All 124 offline tests passed in 36.37 s. All 63 scientific preservation
hashes matched v1.0, and all eight parent pilot files matched their base
commit. An independent check confirmed the fixed coordinates, observation
pairing, common-ID intersections, per-arm RMSEs, and figure readability.
