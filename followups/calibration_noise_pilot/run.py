"""Run the frozen calibration-noise pilot without writing to the v1.0 archive."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from experiments.stage9_model_discrepancy import CAL_STARTS, THRESHOLD, context
from src.discrepancy import discrepancy_loss, parameter_bounds, projected_residual, rk4_observations
from src.identifiability import atomic_json
from src.joint_inverse import projected_adam_kernel
from src.observations import add_measurement_noise
from src.robust_design import frozen_hash

from .analysis import make_figure, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "93d0feeae8f01709e2fe416a3a492eb92dc590c0"
PROTOCOL_COMMIT = "c502b9884004fd9c4eb5e2098f9912cabffb0562"
STAGE9 = ROOT / "docs/stage9_results.json"
TRUTH = np.array([1.0, 0.002])
LEVEL_SEEDS = {"0.5%": (0.005, list(range(11000, 11030))), "2%": (0.02, list(range(11100, 11130)))}
C_SEEDS = list(range(720, 740))
PROBE = [(0.005, 11900), (0.02, 11901)]
C_BOOTSTRAP_SEED = 20261203
A_BOOTSTRAP_SEEDS = {"0.5%": 20261204, "2%": 20261205}
BOOTSTRAPS = 10_000
PARAM_ATOL = [1e-8, 1e-10]
CAL_ATOL = 1e-8
MRE_ATOL = 5e-8
BATCH = 60
STEPS = 2000
LR = 0.05


def check_preservation():
    path = ROOT / "docs/stage12_preservation.json"
    release = subprocess.check_output(
        ["git", "show", "v1.0:docs/stage12_preservation.json"], cwd=ROOT
    )
    if path.read_bytes() != release:
        raise RuntimeError("The preservation manifest differs from v1.0.")
    manifest = json.loads(release)
    for name, expected in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Archive changed: {name}")
    return len(manifest)


def reportable(value):
    """Encode nonfinite diagnostics explicitly so failed fits remain in valid JSON."""
    if isinstance(value, dict):
        return {key: reportable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [reportable(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return reportable(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class Fitter:
    """Batch Stage 9 optimization with coefficients supplied per downstream fit."""

    def __init__(self, ctx, calibration=False):
        self.calibration = calibration
        self.bounds = (jnp.zeros(2), jnp.full(2, 2.0)) if calibration else parameter_bounds("M5")
        lower, upper = self.bounds

        def one(start, state, obs, coefficients):
            def loss(theta):
                if calibration:
                    predicted = rk4_observations(
                        (1.0, 0.002, theta[0], theta[1]), ctx["psi"], ctx["dt"],
                        ctx["dx"], ctx["ti"], ctx["sensors"]
                    )
                    return jnp.mean((predicted - obs) ** 2) / (jnp.mean(obs**2) + 1e-12)
                return discrepancy_loss(
                    theta, ctx["psi"], ctx["dt"], ctx["dx"], ctx["ti"],
                    obs, ctx["sensors"], "M5", coefficients
                )

            run = projected_adam_kernel(loss, start, lower, upper, STEPS, LR, state)
            theta = run["theta"]
            gradient = run["gradient_history"][-1]
            return {
                "state": run["optimizer_state"],
                "kkt": projected_residual(theta, gradient, lower, upper),
                "loss": run["loss_history"][-1],
                "gradient": gradient,
                "proposal_hits": run["proposal_boundary_hits"],
                "bound_contacts": run["parameter_bound_contacts"],
                "finite": jnp.all(jnp.isfinite(run["loss_history"]))
                & jnp.all(jnp.isfinite(run["theta_history"]))
                & jnp.all(jnp.isfinite(run["gradient_history"])),
                "at_bound": (theta <= lower + 1e-8) | (theta >= upper - 1e-8),
            }

        self.kernel = jax.jit(jax.vmap(one))

    def segment(self, starts, states, obs, coefficients):
        count = len(starts)
        # Padding keeps one compiled shape, including continuation. Padded rows are discarded.
        indices = np.minimum(np.arange(BATCH), count - 1)
        args = jax.tree.map(lambda x: jnp.asarray(x[indices]), (starts, states, obs, coefficients))
        result = jax.device_get(self.kernel(*args))
        return jax.tree.map(lambda x: np.array(x[:count]), result)

    def fit(self, starts, obs, coefficients):
        output = []
        for offset in range(0, len(starts), BATCH):
            selection = slice(offset, offset + BATCH)
            start = starts[selection]
            data = obs[selection]
            coeff = coefficients[selection]
            state = {
                "theta": start, "first_moment": np.zeros_like(start),
                "second_moment": np.zeros_like(start), "update_count": np.zeros(len(start), dtype=int),
            }
            initial = self.segment(start, state, data, coeff)
            continued = np.flatnonzero(initial["finite"] & (initial["kkt"] >= THRESHOLD))
            continuations = {}
            if len(continued):
                subset = jax.tree.map(lambda x: x[continued], initial["state"])
                end = self.segment(start[continued], subset, data[continued], coeff[continued])
                continuations = {
                    int(i): jax.tree.map(lambda x: x[k], end)
                    for k, i in enumerate(continued)
                }
            for i in range(len(start)):
                first = jax.tree.map(lambda x: x[i], initial)
                last = continuations.get(i, first)
                theta = last["state"]["theta"]
                finite = first["finite"] and last["finite"] and np.isfinite(last["kkt"])
                passed = bool(finite and last["kkt"] < THRESHOLD)
                values = theta if self.calibration else np.array([theta[0], np.exp(theta[1])])
                output.append(reportable({
                    "start": start[i], "theta": theta, "parameters": values,
                    "initial_kkt": first["kkt"], "kkt": last["kkt"], "gradient": last["gradient"],
                    "initial_loss": first["loss"], "loss": last["loss"],
                    "steps": last["state"]["update_count"], "continued": i in continuations,
                    "proposal_hits": last["proposal_hits"] + (first["proposal_hits"] if i in continuations else 0),
                    "bound_contacts": last["bound_contacts"] + (first["bound_contacts"] if i in continuations else 0),
                    "at_bound": last["at_bound"], "passed": passed,
                    "status": "converged" if passed else "nonstationary" if finite else "nonfinite",
                }))
        return output


def calibrate(fitter, ctx, fraction, seeds):
    records = []
    for seed in seeds:
        obs, noise = add_measurement_noise(ctx["clean"], ctx["ti"], fraction, seed or 0)
        samples = np.asarray(obs).tolist()
        records.append({"seed": seed, "noise": noise, "observations": samples,
                        "observation_hash": frozen_hash(samples)})
    starts = np.asarray(CAL_STARTS)
    size = len(starts)
    observations = np.repeat(np.asarray([r["observations"] for r in records]), size, axis=0)
    fits = fitter.fit(np.tile(starts, (len(records), 1)), observations, np.zeros((len(observations), 2)))
    for i, record in enumerate(records):
        attempts = fits[i * size:(i + 1) * size]
        record["attempts"] = attempts
        record["coefficient_span"] = None
        record["coefficient_pair"] = None
        if not all(row["passed"] for row in attempts):
            record["status"] = "failed_start"
            continue
        span = np.ptp([row["parameters"] for row in attempts], axis=0)
        record["coefficient_span"] = span.tolist()
        if np.max(span) >= 1e-4:
            record["status"] = "multistart_disagreement"
            continue
        best = min(range(size), key=lambda j: attempts[j]["loss"])
        record.update(status="accepted", selected_start_index=best,
                      coefficient_pair=attempts[best]["parameters"])
    return records


def recover(fitter, data, coefficients, start):
    observations = np.asarray([row["observations"] for row in data])
    count = len(data)
    pairs = np.asarray(coefficients).reshape(-1, 2)
    if not len(pairs):
        return []
    observations = np.tile(observations, (len(pairs), 1, 1))
    fit_rows = fitter.fit(np.tile(start, (len(observations), 1)), observations,
                          np.repeat(pairs, count, axis=0))
    for i, fit in enumerate(fit_rows):
        fit["observation_seed"] = data[i % count]["seed"]
        fit["observation_hash"] = data[i % count]["hash"]
    return [fit_rows[i:i + count] for i in range(0, len(fit_rows), count)]


def heldout_data(archive, ctx):
    records = archive["datasets"]["continuum_C/8"]
    if [row["seed"] for row in records] != C_SEEDS:
        raise RuntimeError("Archived C seeds changed.")
    max_error = 0.0
    exact_hashes = 0
    for row in records:
        if frozen_hash(row["observations"]) != row["hash"]:
            raise RuntimeError(f"Archived observation integrity check failed for {row['seed']}.")
        observed, _ = add_measurement_noise(ctx["clean"], ctx["ti"], 0.02, row["seed"])
        max_error = max(max_error, float(np.max(np.abs(np.asarray(observed) - row["observations"]))))
        exact_hashes += frozen_hash(np.asarray(observed).tolist()) == row["hash"]
    if max_error > 1e-12:
        raise RuntimeError(f"Regenerated C observations differ by {max_error:.4g}.")
    return records, {"max_absolute_observation_difference": max_error,
                     "exact_regenerated_observation_hashes": exact_hashes}


def verify_endpoints(rows, reference, label):
    if not all(row["passed"] for row in rows):
        raise RuntimeError(f"{label} has a failed control fit.")
    values = np.array([row["parameters"] for row in rows])
    difference = np.max(np.abs(values - reference), axis=0)
    if np.any(difference > PARAM_ATOL):
        raise RuntimeError(f"{label} exceeds the reproduction tolerance: {difference}.")
    return difference.tolist()


def config(archive, ctx_a, ctx_c):
    return {
        "baseline_commit": BASE, "protocol_commit": PROTOCOL_COMMIT,
        "protocol_sha256": hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "stage9_archive_sha256": hashlib.sha256(STAGE9.read_bytes()).hexdigest(),
        "calibration_levels": LEVEL_SEEDS, "feasibility_fraction_and_seed": PROBE,
        "downstream_fraction": 0.02, "downstream_seeds": C_SEEDS,
        "true_v_nu4": TRUTH.tolist(), "initial_updates": STEPS, "maximum_updates": 2 * STEPS,
        "learning_rate": LR, "adam_betas": [0.9, 0.999], "adam_epsilon": 1e-8,
        "batch_size": BATCH, "kkt_threshold": THRESHOLD, "bound_endpoint_tolerance": 1e-8,
        "calibration_multistart_span_limit": 1e-4, "calibration_starts": CAL_STARTS,
        "calibration_bounds": [[0, 0], [2, 2]],
        "downstream_start": archive["protocol"]["main_start"][:2],
        "downstream_bounds_v_log_nu4": [np.asarray(x).tolist() for x in parameter_bounds("M5")],
        "downstream_reference_pairs": {"M1": [1, 1], "frozen M5": archive["calibrated_coefficients"]},
        "grid_points": ctx_a["n"], "dt": ctx_a["dt"], "steps": ctx_a["steps"], "dx": ctx_a["dx"],
        "calibration_times": (np.asarray(ctx_a["ti"]) * ctx_a["dt"]).tolist(),
        "calibration_sensors": np.asarray(ctx_a["sensors"]).tolist(),
        "downstream_times": (np.asarray(ctx_c["ti"]) * ctx_c["dt"]).tolist(),
        "downstream_sensors": np.asarray(ctx_c["sensors"]).tolist(),
        "control_atol": {"v_nu4": PARAM_ATOL, "c3_c6": CAL_ATOL, "relative_error_fraction": MRE_ATOL,
                         "regenerated_observations": 1e-12},
        "bootstrap": {"draws": BOOTSTRAPS, "C_seed": C_BOOTSTRAP_SEED, "A_seeds": A_BOOTSTRAP_SEEDS},
    }


def run(output):
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root.")
    output = output.resolve()
    if ROOT / "docs" in output.parents or output == ROOT / "docs":
        raise RuntimeError("Choose an output directory outside docs/.")
    output.mkdir(parents=True, exist_ok=True)
    preserved = check_preservation()
    archive = json.loads(STAGE9.read_text())
    ctx_a = context(archive, "continuum_A")
    ctx_c = context(archive, "continuum_C", "8")
    settings = config(archive, ctx_a, ctx_c)
    atomic_json(output / "config.json", settings)
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("The pilot requires the CPU backend and float64.")
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "jax": jax.__version__, "numpy": np.__version__,
                   "jaxlib": jax.lib.__version__, "backend": jax.default_backend()}
    data, control = heldout_data(archive, ctx_c)
    fitter_a = Fitter(ctx_a, calibration=True)
    fitter_c = Fitter(ctx_c)
    start = settings["downstream_start"]
    control_start = perf_counter()
    zero = calibrate(fitter_a, ctx_a, 0.0, [None])[0]
    if zero["status"] != "accepted":
        raise RuntimeError("Clean calibration failed the archived stationarity/agreement rule.")
    frozen = archive["calibrated_coefficients"]
    delta = np.abs(np.array(zero["coefficient_pair"]) - frozen)
    if np.any(delta > CAL_ATOL):
        raise RuntimeError(f"Clean calibration differs from archived M5 by {delta}.")
    control["coefficient_absolute_difference"] = delta.tolist()

    baselines = {}
    for arm, key, coefficients in [("M1", "M1", [1, 1]), ("frozen M5", "M5", frozen)]:
        baseline = recover(fitter_c, data, [coefficients], start)[0]
        baselines[arm] = baseline
        group = archive["noisy"][f"continuum_C/8/{key}"]
        for row, observed in zip(group["runs"], data):
            if row["seed"] != observed["seed"] or row["observation_hash"] != observed["hash"]:
                raise RuntimeError(f"Archived fit is incorrectly paired for {arm}.")
        reference = np.array([row["final"]["parameters"][:2] for row in group["runs"]])
        endpoint_diff = verify_endpoints(baseline, reference, arm)
        error = np.array([row["parameters"] for row in baseline]) - TRUTH
        relative = np.mean(np.abs(error / TRUTH), axis=0)
        archive_relative = group["summary"]["mean_relative_errors"][:2]
        if not np.allclose(relative, archive_relative, rtol=0, atol=MRE_ATOL):
            raise RuntimeError(f"{arm} mean absolute relative error did not reproduce.")
        control[arm] = {"max_parameter_absolute_difference": endpoint_diff,
                        "archived_mean_absolute_relative_error": archive_relative,
                        "reproduced_mean_absolute_relative_error": relative.tolist(),
                        "archived_rmse": np.sqrt(np.mean((reference - TRUTH) ** 2, axis=0)).tolist(),
                        "reproduced_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist()}

    zero["downstream"] = recover(fitter_c, data, [zero["coefficient_pair"]], start)[0]
    reference = np.array([row["parameters"] for row in baselines["frozen M5"]])
    control["zero_vs_frozen_max_parameter_absolute_difference"] = verify_endpoints(
        zero["downstream"], reference, "Zero-noise versus frozen M5")
    control["elapsed_seconds"] = perf_counter() - control_start
    print(f"All deterministic and archived controls pass ({control['elapsed_seconds']:.2f} s).", flush=True)

    feasibility_start = perf_counter()
    feasibility = []
    for fraction, seed in PROBE:
        probe = calibrate(fitter_a, ctx_a, fraction, [seed])[0]
        attempted = []
        if probe["status"] == "accepted":
            attempted = recover(fitter_c, data[:2], [probe["coefficient_pair"]], start)[0]
        feasibility.append({"seed": seed, "status": probe["status"], "downstream_attempted": len(attempted),
                            "downstream_passed": sum(row["passed"] for row in attempted)})
    feasibility_seconds = perf_counter() - feasibility_start
    print(f"Feasibility batch: {feasibility_seconds:.2f} s including any JIT after controls.", flush=True)

    production_start = perf_counter()
    levels = {"0%": [zero]}
    for label, (fraction, seeds) in LEVEL_SEEDS.items():
        rows = calibrate(fitter_a, ctx_a, fraction, seeds)
        accepted = [row for row in rows if row["status"] == "accepted"]
        pairs = [row["coefficient_pair"] for row in accepted]
        for row, fits in zip(accepted, recover(fitter_c, data, pairs, start)):
            row["downstream"] = fits
        levels[label] = rows
        print(f"{label}: {len(accepted)}/{len(rows)} calibrations accepted.", flush=True)

    results = {"environment": environment, "controls": control, "calibrations": levels,
               "downstream_observations": data, "baselines": baselines,
               "preserved_archive_files": preserved, "feasibility": feasibility,
               "feasibility_seconds": feasibility_seconds,
               "production_seconds": perf_counter() - production_start}
    atomic_json(output / "fits.json", results)
    summary = summarize(results, settings)
    atomic_json(output / "summary.json", summary)
    make_figure(summary, levels, output / "comparison.png")
    print(f"Results written to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
