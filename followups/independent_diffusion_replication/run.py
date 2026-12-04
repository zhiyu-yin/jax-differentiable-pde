"""Run the frozen independent N32 experiment with the parent pilot solvers."""

import argparse
import gzip
import hashlib
import io
import json
import platform
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from experiments.stage9_model_discrepancy import CAL_STARTS, context
from followups.calibration_noise_pilot.analysis import (
    bootstrap_weights, coefficient_stats, counts, estimates, metrics,
)
from followups.calibration_noise_pilot.run import Fitter, check_preservation, recover
from followups.crossed_cohort_diagnostic.run import check_fit_pairing
from followups.phase_only_calibration.run import (
    SCALAR_STARTS, ScalarCalibration, fit_calibrations, generate, verify_inputs,
)
from src.identifiability import atomic_json

from .audit_seeds import audit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_COMMIT = "2b43dd9593110c6fbf198de3fab6916e6665104c"
ARMS = ("phase-only", "full")
TRUTH = np.array([1.0, 0.002])
A_CHUNK = 6


def verify_frozen_files(base_commit):
    paths = ("followups/calibration_noise_pilot", "followups/phase_only_calibration",
             "followups/crossed_cohort_diagnostic")
    previous = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", base_commit, *paths], cwd=ROOT, text=True
    ).splitlines()
    if not previous:
        raise RuntimeError("The verified base and its study files are required.")
    frozen = [(base_commit, path) for path in previous]
    frozen.extend((PROTOCOL_COMMIT, (HERE / name).relative_to(ROOT).as_posix())
                  for name in ("protocol.json", "protocol.md", "audit_seeds.py"))
    for commit, path in frozen:
        expected = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        if expected != (ROOT / path).read_bytes():
            raise RuntimeError(f"Frozen file changed: {path}")
    return len(previous)


@contextmanager
def compressed_text(path):
    # A fixed gzip header keeps the numerical records free of timestamps.
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
                yield stream


def fit_arm(name, calibration, downstream, observations, start, path):
    accepted = [row for row in calibration if row["status"] == "accepted"]
    saved = {}
    with compressed_text(path) as stream:
        for offset in range(0, len(accepted), A_CHUNK):
            rows = accepted[offset:offset + A_CHUNK]
            recovered = recover(downstream, observations, [row["coefficient_pair"] for row in rows], start)
            if len(recovered) != len(rows):
                raise RuntimeError(f"Unexpected downstream A row count for {name}.")
            for row, fits in zip(rows, recovered):
                check_fit_pairing(fits, observations)
                saved[row["seed"]] = fits
                record = {
                    "A_seed": row["seed"], "A_hash": row["observation_hash"],
                    "coefficient_pair": row["coefficient_pair"], "downstream": fits,
                }
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            done = min(offset + A_CHUNK, len(accepted))
            if done % 24 == 0 or done == len(accepted):
                print(f"{name}: {done}/{len(accepted)} downstream A rows fitted.", flush=True)
    return saved


def physical_decomposition(values):
    components = {}
    for arm, value in values.items():
        errors = value[:, :, 1] - TRUTH[1]
        bias = float(errors.mean())
        components[arm] = {
            "bias": bias, "squared_bias": bias**2, "variance": float(errors.var(ddof=0)),
            "mse": float(np.mean(errors**2)),
        }
    difference = {key: components["phase-only"][key] - components["full"][key]
                  for key in ("mse", "variance", "squared_bias")}
    closure = difference["mse"] - difference["variance"] - difference["squared_bias"]
    if abs(closure) > 1e-20:
        raise RuntimeError(f"The MSE decomposition does not close: {closure}.")
    return {"arms": components, "phase_minus_full": difference, "closure_residual": closure}


def paired_bootstrap(values, config):
    spec = config["bootstrap"]
    size_a, size_c = values["phase-only"].shape[:2]
    a = bootstrap_weights(spec["seeds"]["A"], spec["draws"], size_a)
    c = bootstrap_weights(spec["seeds"]["C"], spec["draws"], size_c)
    rmse = {}
    for arm, value in values.items():
        squared = (value[:, :, 1] - TRUTH[1])**2
        rmse[arm] = np.sqrt(np.einsum("bi,ij,bj->b", a, squared, c, optimize=True))
    return np.quantile(rmse["phase-only"] - rmse["full"], [0.025, 0.975]).tolist()


def summarize(config, calibration, grids, m1):
    c_ids = config["C_seeds"]
    exclusions, complete = [], []
    by_seed = {arm: {row["seed"]: row for row in calibration[arm]} for arm in ARMS}
    common_accepted = [seed for seed in config["A_seeds"] if all(seed in grids[arm] for arm in ARMS)]
    for seed in config["A_seeds"]:
        rejected = {arm: by_seed[arm][seed]["status"] for arm in ARMS if seed not in grids[arm]}
        failed = {
            arm: [fit["observation_seed"] for fit in grids[arm][seed] if not fit["passed"]]
            for arm in ARMS if seed in grids[arm]
        }
        failed = {arm: ids for arm, ids in failed.items() if ids}
        if rejected or failed:
            exclusions.append({"A_seed": seed, "rejected_calibrations": rejected,
                               "failed_downstream_C_ids": failed})
        else:
            complete.append(seed)

    paired_cells = len(complete) * len(c_ids)
    result = {
        "attempted_A_ids": config["A_seeds"], "attempted_C_ids": c_ids,
        "common_accepted_A_ids": common_accepted, "primary_A_ids": complete,
        "primary_C_ids": c_ids if complete else [], "primary_cells_per_arm": paired_cells,
        "excluded_A_rows": exclusions,
        "excluded_nominal_cells_per_arm": len(config["A_seeds"]) * len(c_ids) - paired_cells,
        "diagnostics": {},
        "M1_diagnostics": counts(m1),
        "M1_failed_C_ids": [row["observation_seed"] for row in m1 if not row["passed"]],
        "primary": None, "secondary": None, "MSE_decomposition": None,
    }
    for arm in ARMS:
        rows = calibration[arm]
        attempted = [fit for fits in grids[arm].values() for fit in fits]
        diagnostic = counts(attempted)
        result["diagnostics"][arm] = {
            "accepted_A_ids": list(grids[arm]),
            "rejected_A_ids": [row["seed"] for row in rows if row["status"] != "accepted"],
            "calibration_starts": counts([fit for row in rows for fit in row["attempts"]]),
            "calibration_failed_start_rows": sum(row["status"] == "failed_start" for row in rows),
            "calibration_disagreement_rows": sum(row["status"] == "multistart_disagreement" for row in rows),
            "coefficient_stats": coefficient_stats(rows),
            "downstream": diagnostic,
            "withheld_C_cells": (len(rows) - len(grids[arm])) * len(c_ids),
            "converged_C_cells_outside_primary": len(attempted) - diagnostic["failed"] - paired_cells,
        }

    if not complete:
        return result
    values = {
        arm: np.array([estimates(grids[arm][seed]) for seed in complete])
        for arm in ARMS
    }
    physical = {arm: metrics(value, TRUTH) for arm, value in values.items()}
    delta = physical["phase-only"]["nu4"]["rmse"] - physical["full"]["nu4"]["rmse"]
    interval = paired_bootstrap(values, config)
    result["primary"] = {
        "physical_metrics": physical, "phase_minus_full_nu4_rmse": delta,
        "paired_95_percentile_interval": interval,
        "interpretation": "lower RMSE" if interval[1] < 0 else "higher RMSE" if interval[0] > 0 else "unresolved",
    }
    result["MSE_decomposition"] = physical_decomposition(values)

    passed = [i for i, fit in enumerate(m1) if fit["passed"]]
    if passed:
        phase_metrics = metrics(values["phase-only"][:, passed], TRUTH)
        m1_metrics = metrics(estimates([m1[i] for i in passed]), TRUTH)
        result["secondary"] = {
            "C_ids": [c_ids[i] for i in passed], "A_ids": complete,
            "physical_metrics": {"phase-only": phase_metrics, "M1": m1_metrics},
            "phase_minus_M1_RMSE": {name: phase_metrics[name]["rmse"] - m1_metrics[name]["rmse"]
                                   for name in ("nu4", "v")},
        }
    return result


def run(output):
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root.")
    config = json.loads((HERE / "protocol.json").read_text())
    preserved = check_preservation()
    parent_files = verify_frozen_files(config["base_commit"])
    if audit(config) != config["collision_audit"]:
        raise RuntimeError("The frozen seed audit did not reproduce.")
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Use float64 CPU execution.")

    output = output.resolve()
    protected = (ROOT / "docs", ROOT / ".git",
                 *(ROOT / "followups" / name for name in ("calibration_noise_pilot",
                                                           "phase_only_calibration",
                                                           "crossed_cohort_diagnostic")))
    if any(output == path or path in output.parents for path in protected):
        raise RuntimeError("Choose an output directory outside the archives and previous studies.")
    output.mkdir(parents=True, exist_ok=False)
    stage9_path = ROOT / "docs/stage9_results.json"
    archive = json.loads(stage9_path.read_text())
    a_ctx, c_ctx = context(archive, "continuum_A"), context(archive, "continuum_C", "8")
    start = archive["protocol"]["main_start"][:2]
    started = perf_counter()
    a = generate(a_ctx, config["A_noise_fraction"], config["A_seeds"], "observation_hash")
    c = generate(c_ctx, config["C_noise_fraction"], config["C_seeds"], "hash")
    verify_inputs(a, c, a_ctx, c_ctx)
    calibration = {
        "phase-only": fit_calibrations(a, ScalarCalibration(a_ctx, 0), [[s, 1] for s in SCALAR_STARTS]),
        "full": fit_calibrations(a, Fitter(a_ctx, calibration=True), CAL_STARTS),
    }
    downstream = Fitter(c_ctx)
    m1 = recover(downstream, c, [[1.0, 1.0]], start)[0]
    check_fit_pairing(m1, c)
    with compressed_text(output / "inputs_calibration_m1.json.gz") as stream:
        json.dump({"A_observations": a, "C_observations": c, "calibration": calibration,
                   "M1": m1}, stream, allow_nan=False, separators=(",", ":"))
    print("Calibration accepted counts:", {
        arm: sum(row["status"] == "accepted" for row in rows) for arm, rows in calibration.items()
    }, flush=True)

    grids = {
        arm: fit_arm(arm, calibration[arm], downstream, c, start, output / f"{arm}.jsonl.gz")
        for arm in ARMS
    }
    summary = summarize(config, calibration, grids, m1)
    summary["verification"] = {
        "base_commit": config["base_commit"], "protocol_commit": PROTOCOL_COMMIT,
        "protocol_json_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "stage9_archive_sha256": hashlib.sha256(stage9_path.read_bytes()).hexdigest(),
        "v1_preserved_files": preserved, "parent_study_preserved_files": parent_files,
        "platform": platform.platform(), "python": platform.python_version(),
        "jax": jax.__version__, "jaxlib": jax.lib.__version__, "numpy": np.__version__,
        "backend": jax.default_backend(), "elapsed_seconds": perf_counter() - started,
    }
    atomic_json(output / "summary.json", summary)
    print(f"Completed the declared run. Results written to {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new results directory.")
    run(parser.parse_args().output_dir)
