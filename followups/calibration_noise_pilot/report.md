# N32 calibration-noise pilot

Noisy estimation of the discrepancy coefficients raised held-out diffusion
RMSE at both positive noise levels. Clean calibration reproduced frozen
M5 exactly. Its point RMSE was slightly below M1, with a paired interval
spanning zero.

| Calibration noise | M1 RMSE | Frozen M5 RMSE | Recalibrated M5 RMSE | Change vs M1 (95% interval) | Change vs frozen M5 (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% | 32.685 | 31.984 | 31.984 | −0.701 [−3.597, 1.937] | 0 [0, 0] |
| 0.5% | 32.685 | 31.984 | 41.980 | +9.295 [4.160, 15.133] | +9.996 [6.128, 15.035] |
| 2% | 32.685 | 31.984 | 71.749 | +39.064 [23.336, 56.027] | +39.765 [24.030, 56.880] |

RMSE and differences are in units of 10⁻⁶ of physical nu4. Relative
to M1, the changes are −2.15%, +28.44%, and +119.52%. Relative to frozen
M5 they are 0%, +31.25%, and +124.33%. The 2% row is conditional on the
27 accepted calibrations.

![Calibrated coefficient pairs and crossed-bootstrap RMSE differences](results/comparison.png)

The left panel shows accepted calibrations. The bars on the right are
descriptive 95% percentile intervals for recalibrated minus reference
RMSE on the same C arrays.

## Controls and protocol

The [protocol](protocol.md) was frozen at
`c502b9884004fd9c4eb5e2098f9912cabffb0562` before noisy fits. The base is
`93d0feeae8f01709e2fe416a3a492eb92dc590c0`. The pilot reuses the Stage 9
operators, RK4-power predictor, optimizer, convergence rule, and sensor
and time masks. The calibration RMS is **0.7976409604241042** across all
32 points at eight positive times in field A. The absolute calibration
noise SD is 0, 0.003988204802120521, or 0.015952819208482082. Time zero is
exact. The normalized squared loss uses all 288 observed calibration
entries. Field C uses the archived eight-sensor design with 2% positive-time
noise and seeds 720–739. Calibration seeds are independent of C.

The clean six-start calibration recovered
`(1.0562544646126, 1.0618708313445455)`, identical to the archived
full-precision pair. All 20 regenerated C arrays matched their archived
hashes. Refitting the C baselines reproduced all per-seed endpoints.
Maximum absolute errors in (v, nu4) were (1.55e−14, 4.70e−16) for M1 and
(5.67e−14, 2.72e−16) for frozen M5. The clean recalibrated downstream
endpoints matched frozen M5 exactly, within the predeclared absolute
tolerances (1e−8, 1e−10). The published **1.3105%** and **1.2582%**
reproduce as mean absolute relative errors. The archived estimates
separately imply RMSEs of **3.26853797e−5** and **3.19839936e−5**.

## Physical errors and propagated dispersion

| Arm | nu4 bias (×10⁻⁶) | nu4 SD (×10⁻⁶) | nu4 RMSE (×10⁻⁶) | nu4 mean absolute relative error |
| --- | ---: | ---: | ---: | ---: |
| M1 | +5.946 | 32.140 | 32.685 | 1.3105% |
| Frozen M5 and recalibrated 0% | −0.460 | 31.981 | 31.984 | 1.2582% |
| Recalibrated 0.5% | −4.646 | 41.722 | 41.980 | 1.6806% |
| Recalibrated 2% | −0.272 | 71.749 | 71.749 | 2.8557% |

| Arm | v bias (×10⁻³) | v SD (×10⁻³) | v RMSE (×10⁻³) | v mean absolute relative error |
| --- | ---: | ---: | ---: | ---: |
| M1 | +2.488 | 1.627 | 2.972 | 0.2578% |
| Frozen M5 and recalibrated 0% | +0.515 | 1.621 | 1.701 | 0.1458% |
| Recalibrated 0.5% | +0.535 | 1.646 | 1.731 | 0.1476% |
| Recalibrated 2% | +0.484 | 1.940 | 2.000 | 0.1635% |

SD is the population SD over the empirical distribution of input IDs.
The point RMSE ranking for v differs from the primary nu4 endpoint.
No paired intervals were estimated for v.

| Calibration noise | Calibration dispersion at fixed C | C dispersion at fixed calibration | RMS shift from frozen M5 on paired cells |
| --- | ---: | ---: | ---: |
| 0% | 0 | 31.981 | 0 |
| 0.5% | 26.869 | 31.921 | 27.194 |
| 2% | 64.229 | 31.995 | 64.229 |

Dispersion values are in units of 10⁻⁶ in nu4. Each is the square root of
the average conditional variance along its input axis. Both can contain
interaction variation. C-induced dispersion stays near 32 × 10⁻⁶, while
calibration-induced dispersion increases substantially. Near-zero mean
bias at 2% coexists with high per-fit error.

## Calibration spread and failures

| Noise | Effective A × C IDs | c3 mean ± sample SD [range] | c6 mean ± sample SD [range] | c3–c6 correlation |
| --- | --- | --- | --- | ---: |
| 0% | 1 × 20 | 1.056254 (fixed) | 1.061871 (fixed) | — |
| 0.5% | 30 × 20 | 1.05543 ± 0.00802 [1.04127, 1.07874] | 1.09454 ± 0.19772 [0.68542, 1.44563] | +0.111 |
| 2% | 27 × 20 | 1.05714 ± 0.03055 [0.96952, 1.12226] | 1.07678 ± 0.47239 [0, 2] | +0.127 |

| Noise | Rejected A datasets | Failed A starts | Converged A starts at bound | Selected A pairs at bound | Failed C fits / attempted | C cells withheld |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0/1 | 0/6 | 0 | 0 | 0/20 | 0 |
| 0.5% | 0/30 | 0/180 | 0 | 0 | 0/600 | 0 |
| 2% | 3/30 | 3/180 | 12 | 2 | 0/540 | 60 |

Seeds 11112, 11113, and 11114 each had one nonstationary endpoint from
start (1,1). The projected residuals were 3.39e−6, 2.37e−5, and 6.57e−6 at
4000 updates. The other five starts converged for each seed. The
all-start rule rejected the datasets and all endpoints are retained.
The two accepted boundary pairs reached c6=0 and c6=2, respectively.
Both baseline arms had 0/20 failures. No downstream endpoint hit a bound.

The bootstrap draws whole A IDs and C IDs independently and reuses the
same C draw across arms. The 600 or 540 cells share both inputs. Both
positive-noise levels have intervals above zero against both references.
The clean comparison against M1 is inconclusive. The estimates at 2%
are conditional on successful calibration. The pilot characterizes the
tested N32 protocol and this small held-out C ensemble. It leaves
calibration precision between 0% and 0.5% and other noise models open.

## Reproduction and validation

Run from the repository root with the project dependencies installed.
This run used macOS 14.7.4 arm64, Python 3.10.8, JAX/jaxlib 0.6.2,
NumPy 2.2.6, and Matplotlib 3.10.9 on CPU.

```sh
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -m followups.calibration_noise_pilot.run \
  --output-dir /tmp/calibration-noise-reproduction
JAX_PLATFORMS=cpu python -m pytest -q
```

Outputs include the [configuration and seeds](results/config.json),
[observations and individual fit diagnostics](results/fits.json),
[metrics and intervals](results/summary.json), and the comparison PNG.
Controls took 8.49 s, followed by a 9.29 s feasibility batch with two extra
calibrations and four successful downstream checks. Those extra seeds are
excluded from the statistics. Production took 64.66 s on this CPU.
All 63 preservation hashes matched v1.0.
The existing offline suite passed with **124 tests in 37.96 s**.
Saved-result checks confirmed exact C pairing, exact calibration time-zero
observations, all declared seeds and starts, and the reported RMSEs.
