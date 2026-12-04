# Why the two N=32 layouts recover diffusion differently

**Spread.** For phase-only, the observed diffusion SD rose by
26.672 ×10⁻⁶ from robust to joint_E. A truth-based local prediction with
the common instrument noise and variation in clean calibration optima
gives a rise of 30.544 ×10⁻⁶, overshooting by 3.872 ×10⁻⁶. Propagating
the same 80 realized noise vectors through the response at the clean
optima gives a rise of 26.947 ×10⁻⁶, within 0.275 ×10⁻⁶ of the
observed rise.

**Signed bias.** The continuum-minus-discrete residual predicts
phase-only biases of +9.386 ×10⁻⁶ on robust and −38.449 ×10⁻⁶ on joint_E,
versus archived means of +10.201 ×10⁻⁶ and −42.840 ×10⁻⁶. The linear
prediction accounts for 90% of the observed 53.041 ×10⁻⁶ downward swing.
The remaining joint_E gap after linearization is −4.391 ×10⁻⁶. After
allowing for the clean nonlinear fit and the realized noise mean,
+0.378 ×10⁻⁶ remains on joint_E.

## Which readings distinguish damping from propagation?

The 16 positive-time readings share the same instrument SD,
0.0082170166. The clean RMS is 0.411 on robust and 0.613 on joint_E,
so relative noise is 2.000% and 1.341%, respectively. For the discrete
model at truth, differentiate those readings with respect to v and
q = log(ν₄). Divide both columns by the instrument SD and remove
from the q column the component parallel to the v column. The
remaining vector gives the change in the readings that adjusting
velocity cannot reproduce. Its norm measures the size of that
change per unit q, in units of instrument SD. A smaller norm means
that the same measurement noise causes a larger error in ν₄.

| Layout | Arm | Angle between v and q columns | Projected q norm | Predicted ν₄ SD at truth | Archived within-A ν₄ SD |
| --- | --- | ---: | ---: | ---: | ---: |
| robust | M1 | 99.48° | 43.11 | 46.396 | 44.511 |
| joint_E | M1 | 77.44° | 25.63 | 78.033 | 70.467 |
| robust | Phase-only | 98.98° | 43.30 | 46.188 | 44.317 |
| joint_E | Phase-only | 77.91° | 26.09 | 76.652 | 70.902 |
| robust | Full | 98.97° | 43.34 | 46.152 | 44.221 |
| joint_E | Full | 77.92° | 26.13 | 76.555 | 70.789 |

SDs are physical ν₄ units ×10⁻⁶. Angle and norm are means over the 79
calibrations for the calibrated arms. The predicted SD is the square
root of the mean conditional variance, using ν₄ divided by the
projected norm for each calibration. For M1, the archived SD is over
the 80 C fits. Its raw whitened q norm falls from 43.70 to 26.26 and
the projected norm falls from 43.11 to 25.63. Most of the loss comes
from a weaker damping response in the selected readings. The columns
remain well separated, although the unprojected columns are farther
from 90° on joint_E.

![Signed diffusion sensitivities and bias contributions by sensor, time, layout and arm](results/reading_contributions.png)

For a single coefficient pair, the square of a top-row value divided
by the sum of squares gives that reading's fraction of the projected
diffusion information. On joint_E, sensor 23 at t=2 supplies 37% of
phase-only information on average across the pairs. On robust, sensors 22 and 19 at t=2 and
sensor 13 at both times supply about 63% together. The bottom row shows
the signed first-order physical shifts from projecting the
continuum-minus-discrete residual onto the diffusion direction. On
joint_E, the phase-only contributions from sensors 20, 23 and 24 at
t=2 are all negative and sum to −54.1 ×10⁻⁶. Sensor 20 at t=1.75
partly offsets them with +17.0 ×10⁻⁶. The plotted phase-only bars
are averages of the per-calibration values, and the full-arm
readouts are in the diagnostics.

## Pooled spread and the role of calibration

| Layout | Arm | Archived pooled SD | SD of clean optima across A | SD of archived conditional means | Predicted pooled SD from saved noise at clean optima |
| --- | --- | ---: | ---: | ---: | ---: |
| robust | M1 | 44.511 | 0 | 0 | 44.414 |
| joint_E | M1 | 70.467 | 0 | 0 | 70.645 |
| robust | Phase-only | 44.318 | 0.291 | 0.283 | 44.213 |
| joint_E | Phase-only | 70.989 | 3.530 | 3.521 | 71.160 |
| robust | Full | 50.486 | 24.359 | 24.358 | 50.395 |
| joint_E | Full | 73.724 | 20.675 | 20.595 | 73.888 |

All SDs are physical ν₄ units ×10⁻⁶. Pooled variance is the mean
within-A variance plus the variance of the conditional means across
A. The diagnostics also separate that second term into clean-optimum
variance, variance of realized mean noise shifts, and twice their
covariance. The within-A term accounts for 99.6% of the increase in
phase-only variance across layouts. Full calibration adds substantial
spread across A even though its within-A SD is close to phase-only.
With M1 the local Gaussian SDs at truth overshoot the observed SDs
by 1.885 and 7.566 ×10⁻⁶ on robust and joint_E. Propagating the saved
noise at the clean optima leaves observed-minus-predicted SDs of
+0.097 and −0.178 ×10⁻⁶. This comparison accounts for the local
curvature of the mismatched model and the variation of the actual
finite C cohort. It does not add new observations.

## Bias from fitting a discrepant model

| Layout | Arm | Linear residual prediction | Clean continuum fit | Archived noisy mean | Noisy mean minus clean |
| --- | --- | ---: | ---: | ---: | ---: |
| robust | M1 | +8.748 | +6.803 | +7.921 | +1.119 |
| joint_E | M1 | −66.952 | −68.658 | −73.120 | −4.462 |
| robust | Phase-only | +9.386 | +9.161 | +10.201 | +1.041 |
| joint_E | Phase-only | −38.449 | −38.297 | −42.840 | −4.543 |
| robust | Full | +4.144 | +3.852 | +4.893 | +1.041 |
| joint_E | Full | −42.717 | −42.656 | −47.182 | −4.526 |

Values are signed shifts from the true ν₄ in physical units ×10⁻⁶.
The linear solve uses the complete whitened Jacobian and the residual
y_continuum − y_discrete at truth. It maps the fitted q shift to
ν₄ using expm1. Its sign predicts the clean fits on both layouts.
For phase-only, linearization misses the joint_E clean shift by
+0.151 ×10⁻⁶ and the robust clean shift by −0.225 ×10⁻⁶. For M1,
the respective misses are −1.706 and −1.945 ×10⁻⁶.
At the phase-only joint_E optima the realized C noise predicts a mean
shift of −4.920 ×10⁻⁶, compared with the observed −4.543 ×10⁻⁶.
The corresponding observed-minus-predicted remainder is
+0.378 ×10⁻⁶, or +0.034 ×10⁻⁶ on robust. The phase-only increase
in MSE across layouts decomposes into +30.754 ×10⁻¹⁰ of variance
and +17.312 ×10⁻¹⁰ of squared bias, in squared ν₄ units. Thus about 64%
of the MSE increase comes from spread and 36% from squared bias.
Together they raise phase-only RMSE from 45.477 to 82.914 ×10⁻⁶.

These are post hoc explanations of the archived field C cohort. They
do not change the 5.3% phase-only advantage on joint_E or resolve the
between-layout contrast in [PR #6's transfer report](../sensor_layout_transfer/report.md).

## Reproduce

The [protocol](protocol.md) starts from verified commit
`eab5ee7d139b363b557c9b296a4c7a716edae96a`. The analysis reused the
original 79 accepted A IDs, excluding 51006, and all 80 saved C
arrays. It performed 318 clean fits with the inherited solver and
verified all archived fits and inputs. All clean fits converged in
2000 updates without bound hits. Centered finite differences at
step 1e-4 agreed with the JAX v and q columns to maximum relative
errors of 4.66e-8 and 1.43e-8. At step 1e-5, three joint_E full-arm
q columns exceeded 1e-7, with a maximum of 1.16e-7. Both steps are
recorded. For both signs of the synthetic perturbation, the linear
solve recovered each coordinate with relative error at most 1.09e-5.

With the repository dependencies installed, run from the repository
root in a checkout containing the base commit and v1.0 tag.

```sh
JAX_PLATFORMS=cpu python -m followups.sensor_layout_mechanism.run \
  --output-dir /tmp/sensor-layout-mechanism
JAX_PLATFORMS=cpu python -m pytest -q
python -c 'from scripts.verify_reproduction import verify_archives; verify_archives()'
```

The [machine-readable diagnostics](results/diagnostics.json) contain
Jacobians, residuals by sensor and time, clean fit diagnostics, and
noise predictions for each coefficient pair. The study ran on macOS
14.7.4 ARM64 with Python 3.10.8, JAX and jaxlib 0.6.2, and NumPy
2.2.6. All 124 offline tests and 63 v1.0 preservation hashes passed.
