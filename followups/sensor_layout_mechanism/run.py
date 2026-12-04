"""Analyze the archived sensor-layout transfer using derivatives and clean fits."""

import argparse
import gzip
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from followups.calibration_noise_pilot.run import Fitter, check_preservation
from followups.crossed_cohort_diagnostic.run import check_fit_pairing
from followups.sensor_layout_transfer.analysis import LAYOUTS
from followups.sensor_layout_transfer.run import archived_calibrations, layout_contexts
from src.discrepancy import rk4_observations
from src.identifiability import atomic_json
from src.robust_design import frozen_hash

from .figure import make_figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "eab5ee7d139b363b557c9b296a4c7a716edae96a"
PARENT = ROOT / "followups/sensor_layout_transfer"
ARMS = ("M1", "phase-only", "full")
FD_STEPS = (1e-5, 1e-4)
SYNTHETIC = np.array([2e-6, -3e-5])


def verify_parent():
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], check=True)
    for path in (PARENT, ROOT / "followups/independent_diffusion_replication",
                 ROOT / "followups/calibration_noise_pilot", ROOT / "src",
                 ROOT / "experiments/stage9_model_discrepancy.py"):
        subprocess.run(["git", "diff", "--exit-code", BASE, "--", str(path)], check=True)
    return check_preservation()


def load_noisy_fits(layout, observations, calibrations):
    directory = PARENT / "results"
    m1 = json.loads((directory / "M1.json").read_bytes())[layout]
    check_fit_pairing(m1, observations)
    fits = {"M1": [m1]}
    for arm in ARMS[1:]:
        with gzip.open(directory / f"{layout}-{arm}.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        for record, row in zip(calibrations[arm], rows, strict=True):
            if ((row["A_seed"], row["A_hash"], row["coefficient_pair"]) !=
                    (record["seed"], record["observation_hash"], record["coefficient_pair"])):
                raise RuntimeError(f"The {layout} {arm} coefficient archive changed.")
            check_fit_pairing(row["downstream"], observations)
        fits[arm] = [row["downstream"] for row in rows]
    for arm, rows in fits.items():
        if not all(fit["passed"] for row in rows for fit in row):
            raise RuntimeError(f"The archived common grid contains a failed {layout} {arm} fit.")
    return {arm: np.asarray([[fit["parameters"] for fit in row] for row in rows])
            for arm, rows in fits.items()}


def derivatives(ctx, truth):
    theta = jnp.array([truth[0], np.log(truth[1])])
    clean = ctx["clean"][1:].reshape(-1)

    def predict(z, pair):
        return rk4_observations((z[0], jnp.exp(z[1]), *pair), ctx["psi"], ctx["dt"],
                                ctx["dx"], ctx["ti"][1:], ctx["sensors"]).reshape(-1)

    jacobian = jax.jacfwd(predict)

    def loss(z, pair):
        return 0.5 * jnp.sum((predict(z, pair) - clean)**2)

    hessian = jax.hessian(loss)

    def one(pair, optimum):
        prediction = predict(theta, pair)
        def differences(step):
            shifts = step * jnp.eye(2)
            return jax.vmap(lambda d: (predict(theta + d, pair) -
                                       predict(theta - d, pair)) / (2 * step))(shifts).T

        finite_diff = jax.vmap(differences)(jnp.array(FD_STEPS))
        perturbed = jax.vmap(lambda d: predict(theta + d, pair) - prediction)(
            jnp.array([SYNTHETIC, -SYNTHETIC])
        )
        return (prediction, jacobian(theta, pair), finite_diff, perturbed,
                jacobian(optimum, pair), hessian(optimum, pair))

    return jax.jit(jax.vmap(one))


def local_diagnostic(truth, fit, clean, noise, sigma, outputs):
    prediction, jac, fd, synthetic, jac_opt, hessian = map(np.asarray, outputs)
    rel_fd = np.linalg.norm(jac - fd, axis=1) / np.linalg.norm(jac, axis=0)
    if np.any(rel_fd[1] >= 1e-7):
        raise RuntimeError(f"Finite-difference Jacobian check failed: {rel_fd}")

    whitened = jac / sigma
    v, q = whitened.T
    v_unit = v / np.linalg.norm(v)
    q_orthogonal = q - (q @ v_unit) * v_unit
    norm = np.linalg.norm(q_orthogonal)
    unit = q_orthogonal / norm
    cosine = float((q @ v_unit) / np.linalg.norm(q))
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    residual = (clean - prediction) / sigma
    delta, _, rank, svals = np.linalg.lstsq(whitened, residual, rcond=None)
    recovered, *_ = np.linalg.lstsq(whitened, synthetic.T / sigma, rcond=None)
    synthetic_relerr = np.abs((recovered.T - [SYNTHETIC, -SYNTHETIC]) / SYNTHETIC)
    if rank != 2 or np.any(synthetic_relerr >= 1e-3):
        raise RuntimeError(f"Rank or synthetic perturbation check failed: {synthetic_relerr}")
    readout_shift = truth[1] * unit * residual / norm
    if not np.isclose(readout_shift.sum(), truth[1] * delta[1], atol=1e-16, rtol=0):
        raise RuntimeError("The per-reading projection does not sum to the fitted linear shift.")

    # Differentiate the clean optimum's stationarity equation with respect to the data.
    eigenvalues = np.linalg.eigvalsh(hessian)
    if eigenvalues[0] <= 0:
        raise RuntimeError("The exact clean least-squares Hessian is not positive definite.")
    clean_nu = fit["parameters"][1]
    optimum_weights = clean_nu * np.linalg.solve(hessian, jac_opt.T)[1]
    truth_weights = truth[1] * unit / (norm * sigma)
    return {
        "clean_fit": fit,
        "clean_physical_nu4_shift": clean_nu - truth[1],
        "linear_theta_shift": delta.tolist(),
        "linear_physical_nu4_shift": float(truth[1] * np.expm1(delta[1])),
        "first_order_physical_nu4_shift": float(truth[1] * delta[1]),
        "whitened_residual_norm": float(np.linalg.norm(residual)),
        "whitened_unexplained_residual_norm": float(np.linalg.norm(residual - whitened @ delta)),
        "whitened_residual_along_diffusion_unit": float(unit @ residual),
        "whitened_jacobian_singular_values": svals.tolist(),
        "whitened_v_norm": float(np.linalg.norm(v)),
        "whitened_q_norm": float(np.linalg.norm(q)),
        "whitened_projected_q_norm": float(norm),
        "jacobian_angle_degrees": float(angle),
        "finite_difference_relative_column_error": rel_fd.tolist(),
        "synthetic_recovered_theta_shifts": recovered.T.tolist(),
        "synthetic_max_coordinate_relative_error": float(synthetic_relerr.max()),
        "clean_hessian_eigenvalues": eigenvalues.tolist(),
        "gaussian_physical_nu4_SD_at_truth": float(truth[1] / norm),
        "gaussian_physical_nu4_SD_at_clean_optimum": float(sigma * np.linalg.norm(optimum_weights)),
        "archived_noise_linear_shifts_at_truth": (noise @ truth_weights).tolist(),
        "archived_noise_linear_shifts_at_clean_optimum": (noise @ optimum_weights).tolist(),
        "readouts": {
            "discrete_prediction_at_truth": prediction.tolist(),
            "jacobian_v_q": jac.tolist(),
            "whitened_q_after_v": q_orthogonal.tolist(),
            "diffusion_information_fraction": (unit**2).tolist(),
            "whitened_continuum_minus_discrete_residual": residual.tolist(),
            "signed_residual_projection_onto_diffusion_unit": (unit * residual).tolist(),
            "first_order_physical_nu4_shift_contribution": readout_shift.tolist(),
        },
    }


def summarize(rows, errors):
    clean = np.array([row["clean_physical_nu4_shift"] for row in rows])
    linear = np.array([row["linear_physical_nu4_shift"] for row in rows])
    noisy_means = errors.mean(axis=1)
    noise_shift = noisy_means - clean
    clean_variance = clean.var()
    mean_noise_shift_variance = noise_shift.var()
    covariance = np.mean((clean - clean.mean()) * (noise_shift - noise_shift.mean()))
    within = np.mean(errors.var(axis=1))
    between = noisy_means.var()
    pooled = errors.var()
    if not np.allclose([within + between, clean_variance + mean_noise_shift_variance + 2 * covariance],
                       [pooled, between], atol=1e-20, rtol=0):
        raise RuntimeError("The empirical population variance decomposition did not close.")

    theory = {}
    for point in ("truth", "clean_optimum"):
        gaussian = np.array([row[f"gaussian_physical_nu4_SD_at_{point}"] for row in rows])
        shifts = np.array([row[f"archived_noise_linear_shifts_at_{point}"] for row in rows])
        theory[point] = {
            "gaussian_within_variance": float(np.mean(gaussian**2)),
            "gaussian_within_SD": float(np.sqrt(np.mean(gaussian**2))),
            "gaussian_pooled_SD_with_clean_optima": float(np.sqrt(np.mean(gaussian**2) + clean_variance)),
            "saved_noise_within_variance": float(np.mean(shifts.var(axis=1))),
            "saved_noise_within_SD": float(np.sqrt(np.mean(shifts.var(axis=1)))),
            "saved_noise_plus_clean_pooled_SD": float((shifts + clean[:, None]).std()),
            "saved_noise_mean_prediction": float(shifts.mean()),
            "saved_noise_mean_unexplained": float((noise_shift - shifts.mean(axis=1)).mean()),
        }
    return {
        "archived_noisy_physical_nu4_RMSE": float(np.sqrt(np.mean(errors**2))),
        "archived_noisy_physical_nu4_SD": float(np.sqrt(pooled)),
        "archived_noisy_physical_nu4_bias": float(errors.mean()),
        "empirical_within_A_variance": float(within),
        "empirical_within_A_SD": float(np.sqrt(within)),
        "empirical_between_conditional_mean_variance": float(between),
        "empirical_between_conditional_mean_SD": float(np.sqrt(between)),
        "clean_optimum_variance": float(clean_variance),
        "clean_optimum_SD": float(np.sqrt(clean_variance)),
        "C_induced_mean_shift_between_A_variance": float(mean_noise_shift_variance),
        "twice_clean_mean_shift_covariance": float(2 * covariance),
        "mean_linear_physical_nu4_shift": float(linear.mean()),
        "mean_clean_physical_nu4_shift": float(clean.mean()),
        "mean_clean_minus_linear": float((clean - linear).mean()),
        "mean_noisy_minus_clean": float(noise_shift.mean()),
        "clean_minus_linear_rms": float(np.sqrt(np.mean((clean - linear)**2))),
        "mean_whitened_projected_q_norm": float(np.mean([row["whitened_projected_q_norm"] for row in rows])),
        "mean_jacobian_angle_degrees": float(np.mean([row["jacobian_angle_degrees"] for row in rows])),
        "noise_predictions": theory,
    }


def run(output):
    if Path.cwd() != ROOT or jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Run from the repository root with float64 JAX CPU execution.")
    started = perf_counter()
    preserved = verify_parent()
    config = json.loads((PARENT / "protocol.json").read_bytes())
    archived = json.loads((PARENT / "results/summary.json").read_bytes())
    if archived["common_A_ids"] != config["A_ids"] or archived["common_C_ids"] != config["C_seeds"]:
        raise RuntimeError("PR #6 common input IDs do not match its protocol.")
    calibrations, parent_noise = archived_calibrations(config)
    contexts, start = layout_contexts(config)
    truth = np.asarray(config["truth_v_nu4"])
    sigma = archived["noise"]["SD_absolute"]
    if sigma != parent_noise["sigma_abs"]:
        raise RuntimeError("Instrument SD mismatch with the parent.")
    with gzip.open(PARENT / "results/observations.json.gz", "rt") as stream:
        inputs = json.load(stream)
    diagnostics = {}
    for layout in LAYOUTS:
        ctx = contexts[layout]
        clean = np.asarray(ctx["clean"])
        observations = inputs["layouts"][layout]
        sensors = config["layout_sensor_indices"][layout]
        noise = np.asarray(inputs["positive_time_full_grid_noise"])[:, :, sensors]
        expected = np.broadcast_to(clean, (len(config["C_seeds"]), *clean.shape)).copy()
        expected[:, 1:, :] += noise
        saved_c = np.asarray([row["observations"] for row in observations])
        max_reconstruction_error = float(np.max(np.abs(saved_c - expected)))
        if ([row["seed"] for row in observations] != config["C_seeds"]
                or not np.isfinite(saved_c).all() or max_reconstruction_error > 1e-12
                or any(frozen_hash(row["observations"]) != row["hash"] for row in observations)):
            raise RuntimeError(f"{layout} saved observations do not reconstruct.")
        noisy = load_noisy_fits(layout, observations, calibrations)
        pairs = {"M1": [[1.0, 1.0]], **{arm: [row["coefficient_pair"] for row in calibrations[arm]]
                                         for arm in ARMS[1:]}}
        n = sum(map(len, pairs.values()))
        fitter = Fitter(ctx)
        derivatives_at = derivatives(ctx, truth)
        flat_pairs = np.asarray([pair for arm in ARMS for pair in pairs[arm]])
        fits = fitter.fit(np.tile(start, (n, 1)), np.broadcast_to(clean, (n, *clean.shape)), flat_pairs)
        if any(not fit["passed"] or any(fit["at_bound"]) for fit in fits):
            raise RuntimeError(f"{layout} clean fit failed or reached a bound.")
        evaluated = derivatives_at(flat_pairs, jnp.asarray([fit["theta"] for fit in fits]))
        arms, offset = {}, 0
        for arm in ARMS:
            ids = [None] if arm == "M1" else config["A_ids"]
            rows = []
            for a_id, pair in zip(ids, pairs[arm], strict=True):
                row = local_diagnostic(truth, fits[offset], clean[1:].ravel(),
                                       noise.reshape(len(noise), -1), sigma,
                                       [field[offset] for field in evaluated])
                row.update(A_id=a_id, coefficients=pair)
                rows.append(row)
                offset += 1
            errors = noisy[arm][:, :, 1] - truth[1]
            summary = summarize(rows, errors)
            parent_layout = archived["layouts"][layout]
            published = (parent_layout["M1_comparison"]["M1"] if arm == "M1"
                         else parent_layout["physical_metrics"][arm])["nu4"]
            np.testing.assert_allclose([summary[f"archived_noisy_physical_nu4_{k}"]
                                        for k in ("bias", "SD", "RMSE")],
                                       [published[k] for k in ("signed_bias", "sd", "rmse")],
                                       atol=1e-15, rtol=0)
            arms[arm] = {"summary": summary, "per_calibration": rows}
        diagnostics[layout] = {
            "readings": [{"time": t, "sensor_index": s} for t in config["observation_times"][1:] for s in sensors],
            "clean_positive_time_observations": clean[1:].ravel().tolist(),
            "max_absolute_saved_observation_reconstruction_error": max_reconstruction_error,
            "arms": arms,
        }
        print(f"{layout}: verified archived endpoints and completed {n} clean fits.", flush=True)
    result = {
        "base_commit": BASE, "A_ids": config["A_ids"], "inherited_excluded_A_id": config["inherited_excluded_A_id"],
        "C_ids": config["C_seeds"], "truth_v_nu4": truth.tolist(), "instrument_SD": sigma,
        "truth_Jacobian_FD_steps": FD_STEPS, "synthetic_theta_perturbation": SYNTHETIC.tolist(),
        "layouts": diagnostics,
        "verification": {
            "v1_preserved_files": preserved, "platform": platform.platform(), "python": platform.python_version(),
            "jax": jax.__version__, "jaxlib": jax.lib.__version__, "numpy": np.__version__,
            "backend": jax.default_backend(), "elapsed_seconds": perf_counter() - started,
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "diagnostics.json", result)
    make_figure(result, output / "reading_contributions.png")
    print(f"Diagnostics and figure saved to {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new output directory.")
    run(parser.parse_args().output_dir.resolve())
