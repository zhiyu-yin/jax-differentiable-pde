# N=32 sensor-layout transfer

| Layout | Phase-only RMSE | Full RMSE | D(L), phase-only minus full | Paired 95% percentile interval |
| --- | ---: | ---: | ---: | ---: |
| robust_noise_weighted | 45.477 | 50.723 | −5.246 | [−7.850, −2.754] |
| joint_E (primary) | 82.914 | 87.530 | −4.615 | [−7.127, −2.446] |

**Placement contrast D(joint_E) − D(robust) = +0.630 [−3.202,
+4.289].** All values above are in physical ν₄ units ×10⁻⁶. The
phase-only advantage transferred to joint_E under the tested conditions,
with 5.3% lower point RMSE than full calibration. The point advantage
was smaller on joint_E, and the interval for the placement contrast
leaves the direction and size of the placement effect unresolved.

![Physical diffusion RMSEs and paired interval estimates for layout transfer](results/comparison.png)

## Why the diffusion contrast changed

The table decomposes the empirical phase-only minus full MSE on the
common grid into population variance and squared bias, in physical
ν₄ units squared ×10⁻¹⁰.

| Layout | Variance difference | Squared-bias difference | MSE difference |
| --- | ---: | ---: | ---: |
| robust_noise_weighted | −5.848 | +0.801 | −5.046 |
| joint_E | −3.958 | −3.909 | −7.867 |

On the robust layout, phase-only traded a larger positive bias for
lower variance. On joint_E, both arms underestimated ν₄ on average,
and phase-only reduced both variance and the magnitude of that bias.
The mean errors on joint_E were −42.840 for phase-only and −47.182
for full, compared with +10.201 and +4.893 on the robust layout, all
in units ×10⁻⁶. The terms sum to the MSE differences before rounding.
The more negative MSE difference on joint_E corresponds to a slightly
smaller RMSE difference because the sum of the two arm RMSEs is larger
on joint_E.

## Secondary comparisons

| Layout | ν₄ RMSE, M1 (×10⁻⁶) | Phase-only minus M1 ν₄ RMSE (×10⁻⁶) | Full minus M1 ν₄ RMSE (×10⁻⁶) | Velocity RMSE, M1 / phase-only / full (×10⁻³) |
| --- | ---: | ---: | ---: | --- |
| robust_noise_weighted | 45.210 | +0.266 | +5.512 | 3.011 / 1.600 / 1.595 |
| joint_E | 101.548 | −18.634 | −14.019 | 3.039 / 1.451 / 1.444 |

These are point comparisons. The calibrated arms reduced velocity RMSE
relative to M1 on both layouts. Phase-only slightly increased diffusion
RMSE relative to M1 on robust and lowered it on joint_E. Absolute
diffusion RMSE was higher on joint_E for all three arms.

## Paired inputs and fit accounting

The archived eight-sensor layouts use times 0, 1.75 and 2. The
[protocol](protocol.md) records their indices and fixed rules. The
downstream truth was v=1 and ν₄=0.002 on continuum field C. The same 79
saved phase-only and full coefficient pairs from 0.5%-noise field A
were used on both layouts. A ID 51006 remained excluded by the original
full-calibration convergence rule. This study is conditional on the
inherited accepted calibration ensemble.

Noise was added at positive times with one absolute SD of
0.008217016626615616. Clean RMS over the 16 positive-time readings was
0.4108508313 on robust and 0.6125899818 on joint_E. The resulting
relative noise SDs were 2.000% and 1.341%, respectively. The shared
sensor at grid index 31 received identical perturbations at both
positive times, and all time-zero readings were exact.

| Layout | Arm | Attempted | Failed | At a bound | Continued | Excluded after fitting |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| robust_noise_weighted | Phase-only | 6,320 | 0 | 0 | 0 | 0 |
| robust_noise_weighted | Full | 6,320 | 0 | 0 | 0 | 0 |
| robust_noise_weighted | M1 | 80 | 0 | 0 | 0 | 0 |
| joint_E | Phase-only | 6,320 | 0 | 0 | 0 | 0 |
| joint_E | Full | 6,320 | 0 | 0 | 0 | 0 |
| joint_E | M1 | 80 | 0 | 0 | 0 | 0 |

No fit recorded a proposal leaving the bounds or a parameter touching
a bound. The common grid was 79 A IDs × 80 C IDs, with no new
exclusions. The effective counts are 79 calibrations and 80
observations, and each layout shares both inputs. The 10,000 bootstrap
draws resampled whole A and C IDs independently and reused each draw
across both layouts and both calibrated arms.

The [independent replication](../independent_diffusion_replication/report.md)
reported 9.2% lower diffusion RMSE for phase-only on the robust layout
with its own C cohort. The concurrent robust arm here shows a 10.3%
point reduction with new C draws and the same A ensemble. The original
9.2% estimate and its interpretation stay with that replication.

## Reproduce

Base `1ab3b30920858804eaa84f298d44bda060b5693a`. The protocol and
[seed record](protocol.json) were committed at
`0ab27801f5e49ebd7b2dc48feafcd1195b461bd9` before observation
generation. With the repository dependencies installed, run in a
checkout containing that commit and the v1.0 tag. Choose a new output
directory.

```sh
JAX_PLATFORMS=cpu python -m followups.sensor_layout_transfer.run \
  --output-dir /tmp/sensor-layout-transfer
JAX_PLATFORMS=cpu python -m pytest -q
python -c 'from scripts.verify_reproduction import verify_archives; verify_archives()'
```

The CPU run took 496 s on macOS 14.7.4 ARM64 with Python 3.10.8,
JAX and jaxlib 0.6.2, and NumPy 2.2.6. All 124 offline tests and 63
v1.0 hashes passed. An independent audit reconstructed the observations
and verified the fit pairing, RMSEs, MSE components and resampled
intervals using explicit A and C indices. The
[summary](results/summary.json) contains the full-precision results,
IDs, and diagnostics. The
[observation archive](results/observations.json.gz) includes full-grid
noise and both layouts' observations. [M1 fits](results/M1.json) and
the compressed fit tables retain per-fit endpoints and convergence
diagnostics for
[robust phase-only](results/robust_noise_weighted-phase-only.jsonl.gz),
[robust full](results/robust_noise_weighted-full.jsonl.gz),
[joint_E phase-only](results/joint_E-phase-only.jsonl.gz), and
[joint_E full](results/joint_E-full.jsonl.gz).
