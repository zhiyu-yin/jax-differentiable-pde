# Fixed-budget N32 diffusion replication

Frozen before generating data. Base commit
`4d185d8eb8e924179b872729d5084e47a6338580` contains the completed
post hoc crossed diagnostic. The independent primary analysis uses
exactly 80 new A datasets and 80 new C arrays, regardless of outcome.
The explicit lists are in [protocol.json](protocol.json). A uses seeds
51000–51079 and C uses 52000–52079. The collision audit checks seed
fields in all archived Stage and follow-up JSON at the base, including
pilot production and feasibility schedules, and the source-only
clean-control and validation seeds reviewed in the historical code.
The streams are disjoint from each other and from the prior recorded IDs.

Reuse PR #3's N32 field definitions, v=1 and nu4=0.002, RK4-power
predictor, observation times, sensors, normalized squared loss,
and float64 projected Adam. A is full grid at 0, 0.25, …, 2.
Calibration fixes the known physics, adds iid Gaussian noise at
0.5% of the clean positive-time RMS across all 256 positive-time
values, keeps time zero exact, and fits all 288 values. C adds iid
Gaussian noise at 2% of the clean positive-time RMS across the
16 selected positive-time values. The archived moderate C sensors
are [9, 11, 13, 19, 22, 27, 29, 31] at [0, 1.75, 2]. C time zero
remains exact. Reuse each realized C array for all arms.

Fit phase-only (c6 held at 1) with the five free starts
[0, 0.5, 1, 1.5, 2], and full with the six archived starts, on the
same A arrays. Apply the existing [0,2] free bounds, learning rate
0.05, 2000 updates plus same-state continuation to 4000 if projected
KKT residual is at least 1e−7. Accept a calibration only if all starts
are finite and below 1e−7, and each free coordinate spans less than
1e−4 across starts. Select the lowest loss among passing starts.
Record bound contacts separately from failures. For each accepted
pair, use the existing C solver for (v, log nu4), with the same
2000/4000 continuation, threshold, v in [0.5,1.5], nu4 in
[0.0001,0.02], and start (0.9, log 0.0015). Fit M1 once per C ID.

The primary estimand is phase-only minus full RMSE of physical nu4,
from individual squared errors on the crossed grid. The RMSEs are
computed separately before subtraction. Each calibrated arm attempts
all C IDs for each calibration it accepts. The common grid uses A
IDs accepted by both arms with all 80 downstream endpoints converged
in both. If an endpoint fails, retain its diagnostics, exclude that
A row from the paired analysis, and report the named exclusions,
withheld fits and resulting conditioning. Bound endpoints that pass
stationarity remain eligible. No failed IDs are replaced. If no common
A row remains, report an unavailable primary comparison. M1 failures
affect only the secondary phase-only minus M1 comparisons, which
use converged M1 C IDs and the retained primary A IDs. Report total
and common IDs, optimizer failures, and excluded cells.

Compute a descriptive paired 95% percentile interval from 10,000
draws independently resampling whole retained A IDs and whole C IDs
with NumPy default_rng seeds 20261230 and 20261231. Share each draw
across arms. The interval is conditional on the observed inputs and
any retained-row screen. Negative values favor phase-only. If the
interval spans zero, report the remaining uncertainty and end the
planned run at 80 × 80.

On the same primary grid decompose phase-minus-full empirical MSE into
the population variance difference and squared-bias difference in
physical nu4. Check closure to 1e−20 absolute in squared units and show
both terms. Report phase-only versus M1 for nu4 and v as secondary
point comparisons. Earlier cohorts and their pooled diagnostic are
historical context and never enter the new estimate or its interval.
