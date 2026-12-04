"""Replay the archived pilot and run the preregistered fresh crossed comparison."""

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
from followups.calibration_noise_pilot.run import (
    CAL_ATOL, LR, STEPS, Fitter, check_preservation, recover, verify_endpoints,
)
from src.discrepancy import projected_residual, rk4_observations
from src.identifiability import atomic_json
from src.joint_inverse import projected_adam_kernel
from src.observations import add_measurement_noise
from src.robust_design import frozen_hash

from .analysis import summarize, write_figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = "followups/calibration_noise_pilot"
BASE = "8931ce8441f5c4951c954fc1b1ccdf5b1ac28193"
PROTOCOL_COMMIT = "c9f3482741887d49c27f4f958178e1b4e899cd4b"
A_SEEDS = list(range(12300, 12330))
C_SEEDS = list(range(12400, 12420))
SCALAR_STARTS = [0.0, 0.5, 1.0, 1.5, 2.0]
COHORTS = ("archived 0%", "archived 0.5%", "archived 2%", "fresh 0.5%")
INPUT_KEYS = ("seed", "noise", "observations", "observation_hash")
BOOTSTRAP = {
    "draws": 10_000,
    "observation_seeds": {"archived": 20261210, "fresh": 20261211},
    "calibration_seeds": dict(zip(COHORTS[1:], [20261212, 20261213, 20261214])),
}


class ScalarCalibration(Fitter):
    """Fit one free coordinate using the parent pilot's batched continuation."""

    def __init__(self, a, free):
        self.calibration = True
        fixed = 1 - free
        lower = jnp.zeros(2).at[fixed].set(1)
        upper = jnp.full(2, 2.0).at[fixed].set(1)
        free_slice = slice(free, free + 1)

        def one(start, state, observations, _):
            def loss(theta):
                pair = theta.at[fixed].set(1.0)
                predicted = rk4_observations(
                    (1.0, 0.002, pair[0], pair[1]),
                    a["psi"], a["dt"], a["dx"], a["ti"], a["sensors"],
                )
                return jnp.mean((predicted - observations) ** 2) / (jnp.mean(observations**2) + 1e-12)

            run = projected_adam_kernel(loss, start, lower, upper, STEPS, LR, state)
            theta = run["theta"]
            gradient = run["gradient_history"][-1]
            return {
                "state": run["optimizer_state"],
                "kkt": projected_residual(theta[free_slice], gradient[free_slice],
                                          lower[free_slice], upper[free_slice]),
                "loss": run["loss_history"][-1],
                "gradient": gradient,
                "proposal_hits": run["proposal_boundary_hits"].at[fixed].set(0),
                "bound_contacts": run["parameter_bound_contacts"].at[fixed].set(0),
                "at_bound": ((theta <= lower + 1e-8) | (theta >= upper - 1e-8)).at[fixed].set(False),
                "finite": jnp.all(jnp.isfinite(run["loss_history"]))
                & jnp.all(jnp.isfinite(run["theta_history"]))
                & jnp.all(jnp.isfinite(run["gradient_history"])),
            }

        self.kernel = jax.jit(jax.vmap(one))


def calibration_arms(a):
    phase_starts = [[x, 1.0] for x in SCALAR_STARTS]
    damping_starts = [[1.0, x] for x in SCALAR_STARTS]
    return {
        "phase-only": (ScalarCalibration(a, 0), phase_starts),
        "damping-only": (ScalarCalibration(a, 1), damping_starts),
        "full": (Fitter(a, calibration=True), CAL_STARTS),
    }


def fit_calibrations(records, fitter, starts):
    per_dataset = len(starts)
    observations = np.repeat(np.array([row["observations"] for row in records]), per_dataset, axis=0)
    fits = fitter.fit(np.tile(starts, (len(records), 1)), observations, np.zeros((len(observations), 2)))
    rows = []
    for i, record in enumerate(records):
        attempts = fits[i * per_dataset:(i + 1) * per_dataset]
        row = dict(seed=record["seed"], observation_hash=record["observation_hash"], attempts=attempts,
                   coefficient_pair=None, coefficient_span=None, status="failed_start")
        rows.append(row)
        if not all(fit["passed"] for fit in attempts):
            continue
        span = np.ptp([fit["parameters"] for fit in attempts], axis=0)
        row.update(coefficient_span=span.tolist(), status="multistart_disagreement")
        if np.max(span) < 1e-4:
            selected = min(range(per_dataset), key=lambda j: attempts[j]["loss"])
            row.update(status="accepted", selected_start_index=selected,
                       coefficient_pair=attempts[selected]["parameters"])
    return rows


def fit_references(fitter, c, pairs, start):
    rows = dict(zip(pairs, recover(fitter, c, list(pairs.values()), start)))
    for name, fits in rows.items():
        if not all(fit["passed"] for fit in fits):
            raise RuntimeError(f"Fixed-reference fit failed for {name}.")
    return rows


def fit_arms(arms, downstream, a, c, start):
    output = {}
    for name, (fitter, starts) in arms.items():
        rows = fit_calibrations(a, fitter, starts)
        accepted = [row for row in rows if row["status"] == "accepted"]
        pairs = [row["coefficient_pair"] for row in accepted]
        for row, fits in zip(accepted, recover(downstream, c, pairs, start)):
            row["downstream"] = fits
        print(f"{name}: {len(accepted)}/{len(rows)} accepted", flush=True)
        output[name] = rows
    return output


def replay_full(rows, reference, level):
    if len(rows) != len(reference):
        raise RuntimeError("Full-calibration replay has an unexpected row count.")
    differences = [np.zeros(2), np.zeros(2)]
    for new, old in zip(rows, reference):
        if any(new[key] != old[key] for key in ("seed", "observation_hash", "status")):
            raise RuntimeError(f"Full-calibration replay differs at {level}, seed {old['seed']}.")
        if [x["status"] for x in new["attempts"]] != [x["status"] for x in old["attempts"]]:
            raise RuntimeError(f"Full-calibration start status differs at {level}, seed {old['seed']}.")
        if old["status"] != "accepted":
            continue
        delta = np.abs(np.array(new["coefficient_pair"]) - old["coefficient_pair"])
        if np.any(delta > CAL_ATOL):
            raise RuntimeError(f"Coefficient replay differs by {delta}.")
        expected = np.asarray([x["parameters"] for x in old["downstream"]])
        difference = verify_endpoints(new["downstream"], expected, f"{level} full replay")
        differences[0] = np.maximum(differences[0], delta)
        differences[1] = np.maximum(differences[1], difference)
    return {"coefficient_max_absolute_difference": differences[0].tolist(),
            "physical_max_absolute_difference": differences[1].tolist(),
            "calibration_statuses_match": True, "optimizer_start_statuses_match": True}


def verify_inputs(a, c, ctx_a, ctx_c):
    for rows, ctx, hash_key in [(a, ctx_a, "observation_hash"), (c, ctx_c, "hash")]:
        for row in rows:
            if frozen_hash(row["observations"]) != row[hash_key]:
                raise RuntimeError(f"Observation hash mismatch for seed {row['seed']}.")
            if not np.array_equal(row["observations"][0], np.asarray(ctx["clean"][0])):
                raise RuntimeError(f"Initial observation differs for seed {row['seed']}.")


def generate(ctx, fraction, seeds, hash_key):
    output = []
    for seed in seeds:
        values, noise = add_measurement_noise(ctx["clean"], ctx["ti"], fraction, seed)
        samples = np.asarray(values).tolist()
        output.append({"seed": seed, "noise": noise, "observations": samples,
                       hash_key: frozen_hash(samples)})
    return output


def verify_previous_pilot():
    entries = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, PILOT],
                                      cwd=ROOT, text=True).splitlines()
    if not entries:
        raise RuntimeError("The original pilot commit is missing.")
    for path in entries:
        original = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)
        if (ROOT / path).read_bytes() != original:
            raise RuntimeError(f"Original pilot file changed: {path}")
    return len(entries)


def run(output):
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root.")
    output = output.resolve()
    for protected in (ROOT / "docs", ROOT / PILOT, ROOT / ".git"):
        if output == protected or protected in output.parents:
            raise RuntimeError(f"Choose an output directory outside {protected.name}/.")
    archives = check_preservation()
    previous_files = verify_previous_pilot()
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("This comparison requires float64 CPU execution.")

    output.mkdir(parents=True, exist_ok=True)
    pilot_path = ROOT / PILOT / "results/fits.json"
    pilot = json.loads(pilot_path.read_text())
    stage9 = json.loads((ROOT / "docs/stage9_results.json").read_text())
    ctx_a = context(stage9, "continuum_A")
    ctx_c = context(stage9, "continuum_C", "8")
    arms = calibration_arms(ctx_a)
    downstream = Fitter(ctx_c)
    start = stage9["protocol"]["main_start"][:2]
    pairs = {"M1": [1.0, 1.0], "frozen M5": stage9["calibrated_coefficients"]}
    config = {
        "base_commit": BASE, "protocol_commit": PROTOCOL_COMMIT,
        "protocol_sha256": hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "pilot_fits_sha256": hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
        "truth_v_nu4": [1.0, 0.002], "grid_points": 32, "rk4_dt": ctx_a["dt"],
        "calibration_full_grid_times": (np.asarray(ctx_a["ti"]) * ctx_a["dt"]).tolist(),
        "C_sensor_indices": np.asarray(ctx_c["sensors"]).tolist(),
        "C_times": (np.asarray(ctx_c["ti"]) * ctx_c["dt"]).tolist(),
        "C_sigma_fraction": 0.02, "fresh_A_sigma_fraction": 0.005,
        "fresh_A_seeds": A_SEEDS, "fresh_C_seeds": C_SEEDS,
        "archived_A_sigma_fractions": [0.0, 0.005, 0.02],
        "archived_A_seeds": {level: [row["seed"] for row in rows]
                             for level, rows in pilot["calibrations"].items()},
        "archived_C_seeds": [row["seed"] for row in pilot["downstream_observations"]],
        "calibration_starts": {name: starts for name, (_, starts) in arms.items()},
        "calibration_free_bounds": [0.0, 2.0], "downstream_start_v_log_nu4": start,
        "downstream_v_bounds": [0.5, 1.5], "downstream_nu4_bounds": [1e-4, 0.02],
        "reference_pairs": pairs, "learning_rate": LR, "kkt_threshold": THRESHOLD,
        "initial_updates": STEPS, "update_cap": 2 * STEPS, "multistart_span": 1e-4,
        "bootstrap": BOOTSTRAP,
    }
    atomic_json(output / "config.json", config)

    started = perf_counter()
    archived_c = pilot["downstream_observations"]
    references = fit_references(downstream, archived_c, pairs, start)
    controls = {"references_max_absolute_difference": {
        name: verify_endpoints(rows, np.asarray([fit["parameters"] for fit in pilot["baselines"][name]]), name)
        for name, rows in references.items()
    }}
    cohorts = {}
    for level, name in zip(("0%", "0.5%", "2%"), COHORTS[:3]):
        original = pilot["calibrations"][level]
        a = [{key: row[key] for key in INPUT_KEYS} for row in original]
        verify_inputs(a, archived_c, ctx_a, ctx_c)
        print(name, flush=True)
        fitted = fit_arms(arms, downstream, a, archived_c, start)
        controls[name] = replay_full(fitted["full"], original, name)
        cohorts[name] = {"A": a, "C_stream": "archived", "calibrated_arms": fitted}
    clean = cohorts["archived 0%"]["calibrated_arms"]["full"][0]["downstream"]
    frozen = np.asarray([row["parameters"] for row in references["frozen M5"]])
    controls["clean_full_vs_frozen_max_absolute_difference"] = verify_endpoints(clean, frozen, "clean full")
    print(f"Archived controls passed in {perf_counter() - started:.2f} s.", flush=True)

    fresh_a = generate(ctx_a, 0.005, A_SEEDS, "observation_hash")
    fresh_c = generate(ctx_c, 0.02, C_SEEDS, "hash")
    verify_inputs(fresh_a, fresh_c, ctx_a, ctx_c)
    fresh_references = fit_references(downstream, fresh_c, pairs, start)
    print("fresh 0.5%", flush=True)
    cohorts["fresh 0.5%"] = {"A": fresh_a, "C_stream": "fresh",
                             "calibrated_arms": fit_arms(arms, downstream, fresh_a, fresh_c, start)}
    result = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "jax": jax.__version__, "jaxlib": jax.lib.__version__,
                        "numpy": np.__version__, "backend": jax.default_backend()},
        "preserved_v1_files": archives, "preserved_pilot_files": previous_files,
        "controls": controls, "cohorts": cohorts, "elapsed_seconds": perf_counter() - started,
        "C_streams": {"archived": {"observations": archived_c, "references": references},
                      "fresh": {"observations": fresh_c, "references": fresh_references}},
        "original_pilot_rejected_2_percent": [
            row for row in pilot["calibrations"]["2%"] if row["status"] != "accepted"
        ],
    }
    atomic_json(output / "fits.json", result)
    summary = summarize(result, config)
    atomic_json(output / "summary.json", summary)
    write_figure(summary, output / "comparison.png")
    print(f"Results written to {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
