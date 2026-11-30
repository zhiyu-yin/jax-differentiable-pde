"""Fill the two missing N32 crossings from saved coefficients and observations."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from experiments.stage9_model_discrepancy import context
from followups.calibration_noise_pilot.analysis import bootstrap_weights, counts, estimates, metrics
from followups.calibration_noise_pilot.run import Fitter, check_preservation, recover
from followups.phase_only_calibration.run import verify_inputs
from src.identifiability import atomic_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "7878b96c64bea389172d21e0df5621db3b452254"
PROTOCOL_COMMIT = "2244ca956dbd51f9a6c499e07cb44faba64653bb"
STUDIES = ("followups/calibration_noise_pilot", "followups/phase_only_calibration")
SAVED = ROOT / STUDIES[1] / "results"
TAGS = ("archived", "fresh")
ARMS = ("phase-only", "full")
TRUTH = np.array([1.0, 0.002])
DRAWS = 10_000
BOOT_SEEDS = {"A": [20261221, 20261222], "C": [20261223, 20261224]}
A_SEEDS = {"archived": list(range(11000, 11030)), "fresh": list(range(12300, 12330))}
C_SEEDS = {"archived": list(range(720, 740)), "fresh": list(range(12400, 12420))}
ENDPOINTS = (("nu4", "full"), ("nu4", "M1"), ("v", "M1"))


def verify_studies():
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE, *STUDIES], cwd=ROOT, text=True
    ).splitlines()
    if not names:
        raise RuntimeError("The parent study commit is missing.")
    for name in names:
        expected = subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)
        if (ROOT / name).read_bytes() != expected:
            raise RuntimeError(f"Completed study file changed: {name}")
    return len(names)


def check_fit_pairing(fits, observations):
    expected = [(row["seed"], row["hash"]) for row in observations]
    actual = [(fit["observation_seed"], fit["observation_hash"]) for fit in fits]
    if actual != expected:
        raise RuntimeError("A C endpoint is mispaired or missing.")
    for fit in fits:
        if fit["passed"] and (not np.isfinite(fit["parameters"]).all() or
                              not 0 <= fit["kkt"] < 1e-7):
            raise RuntimeError("An endpoint marked converged fails the parent fit rule.")


def verify_saved_inputs(saved, ctx_a, ctx_c):
    all_ids = [seed for group in (*A_SEEDS.values(), *C_SEEDS.values()) for seed in group]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("The declared A and C IDs overlap.")
    coefficients, observations, references = {}, {}, {}
    for tag in TAGS:
        cohort = saved["cohorts"][f"{tag} 0.5%"]
        a = cohort["A"]
        stream = saved["C_streams"][tag]
        c = observations[tag] = stream["observations"]
        if ([row["seed"] for row in a] != A_SEEDS[tag] or
                [row["seed"] for row in c] != C_SEEDS[tag] or cohort["C_stream"] != tag):
            raise RuntimeError(f"{tag} seed schedules or C stream differ.")
        verify_inputs(a, c, ctx_a, ctx_c)
        references[tag] = stream["references"]["M1"]
        check_fit_pairing(references[tag], c)
        if not all(fit["passed"] for fit in references[tag]):
            raise RuntimeError(f"A saved M1 endpoint failed in {tag} C.")

        coefficients[tag] = {}
        for arm in ARMS:
            rows = cohort["calibrated_arms"][arm]
            identities = [(row["seed"], row["observation_hash"]) for row in rows]
            if identities != [(row["seed"], row["observation_hash"]) for row in a]:
                raise RuntimeError(f"{tag} {arm} coefficient records do not match their A arrays.")
            for row in rows:
                pair = np.asarray(row["coefficient_pair"])
                attempts = row["attempts"]
                selected = row["selected_start_index"]
                if (row["status"] != "accepted" or not all(attempt["passed"] for attempt in attempts)
                        or np.max(np.ptp([attempt["parameters"] for attempt in attempts], axis=0)) >= 1e-4
                        or selected != min(range(len(attempts)), key=lambda i: attempts[i]["loss"])
                        or not np.array_equal(pair, attempts[selected]["parameters"])
                        or not np.all(np.isfinite(pair) & (pair >= 0) & (pair <= 2))
                        or (arm == "phase-only" and pair[1] != 1)):
                    raise RuntimeError(f"Invalid saved coefficient record for {tag} {arm} {row['seed']}.")
                check_fit_pairing(row["downstream"], c)
                if not all(fit["passed"] for fit in row["downstream"]):
                    raise RuntimeError("The saved diagonal grid is incomplete.")
            coefficients[tag][arm] = rows

    return coefficients, observations, references


def metrics_for_block(block, references, indices):
    values = {
        arm: np.array([estimates(block[arm][i]["downstream"]) for i in indices])
        for arm in ARMS
    }
    values["M1"] = estimates(references)
    return {arm: metrics(data, TRUTH) for arm, data in values.items()}


def contrast(block_metrics, parameter, reference):
    return block_metrics["phase-only"][parameter]["rmse"] - block_metrics[reference][parameter]["rmse"]


def verify_diagonals(coefficients, references, old_summary):
    for tag, published in zip(TAGS, ("-8.849", "-4.438")):
        old = old_summary[f"{tag} 0.5%"]
        result = metrics_for_block(coefficients[tag], references[tag], range(30))
        for arm in (*ARMS, "M1"):
            for parameter in ("v", "nu4"):
                if abs(result[arm][parameter]["rmse"] - old["metrics"][arm][parameter]["rmse"]) > 1e-12:
                    raise RuntimeError(f"{tag} {arm} {parameter} RMSE does not reproduce.")
        old_contrasts = {(row["parameter"], row["reference"]): row["rmse_difference"]
                         for row in old["comparisons"] if row["arm"] == "phase-only"}
        for endpoint in ENDPOINTS:
            if abs(contrast(result, *endpoint) - old_contrasts[endpoint]) > 1e-12:
                raise RuntimeError(f"{tag} contrast {endpoint} does not reproduce.")
        if f"{contrast(result, 'nu4', 'full') * 1e6:.3f}" != published:
            raise RuntimeError(f"{tag} primary contrast does not match the published rounding.")


def fit_crossing(fitter, source, c, start):
    block = {}
    for arm in ARMS:
        rows = source[arm]
        recovered = recover(fitter, c, [row["coefficient_pair"] for row in rows], start)
        if len(recovered) != len(rows):
            raise RuntimeError(f"Unexpected A row count for {arm}.")
        block[arm] = []
        for row, fits in zip(rows, recovered):
            check_fit_pairing(fits, c)
            block[arm].append({
                key: row[key] for key in ("seed", "observation_hash", "coefficient_pair", "selected_start_index")
            } | {"downstream": fits})
    return block


def stratified_weights(sizes, seeds):
    return np.concatenate([
        bootstrap_weights(seed, DRAWS, size) * (size / sum(sizes))
        for size, seed in zip(sizes, seeds)
    ], axis=1)


def analyze(blocks, references):
    retained, excluded = {}, {}
    for a in TAGS:
        retained[a], excluded[a] = [], []
        for i, seed in enumerate(A_SEEDS[a]):
            failures = [
                {"C_cohort": c, "arm": arm, "C_seed": fit["observation_seed"], "status": fit["status"]}
                for c in TAGS for arm in ARMS for fit in blocks[a, c][arm][i]["downstream"]
                if not fit["passed"]
            ]
            if failures:
                excluded[a].append({"A_seed": seed, "failed_endpoints": failures})
            else:
                retained[a].append(i)
        if not retained[a]:
            raise RuntimeError(f"No complete rows remain in {a} A.")

    table = {}
    delta = np.zeros((2, 2))
    square_blocks = {arm: [] for arm in ARMS}
    for i, a in enumerate(TAGS):
        row_squares = {arm: [] for arm in ARMS}
        for j, c in enumerate(TAGS):
            block = blocks[a, c]
            values = metrics_for_block(block, references[c], retained[a])
            delta[i, j] = contrast(values, "nu4", "full")
            table[f"{a} A × {c} C"] = {
                "source": "saved" if a == c else "new",
                "A_ids": [A_SEEDS[a][idx] for idx in retained[a]], "C_ids": C_SEEDS[c],
                "metrics": values, "primary_nu4_difference": delta[i, j],
                "secondary_nu4_difference_vs_M1": contrast(values, "nu4", "M1"),
                "secondary_v_difference_vs_M1": contrast(values, "v", "M1"),
                "diagnostics": {
                    arm: counts([fit for row in block[arm] for fit in row["downstream"]])
                    for arm in ARMS
                },
            }
            for arm in ARMS:
                nu = np.array([estimates(block[arm][idx]["downstream"])[:, 1]
                               for idx in retained[a]])
                row_squares[arm].append((nu - TRUTH[1]) ** 2)
        for arm in ARMS:
            square_blocks[arm].append(np.concatenate(row_squares[arm], axis=1))

    a_sizes = [len(retained[tag]) for tag in TAGS]
    c_sizes = [len(C_SEEDS[tag]) for tag in TAGS]
    aw = stratified_weights(a_sizes, BOOT_SEEDS["A"])
    cw = stratified_weights(c_sizes, BOOT_SEEDS["C"])
    rmse, boot = {}, {}
    for arm in ARMS:
        squared = np.concatenate(square_blocks[arm], axis=0)
        rmse[arm] = float(np.sqrt(np.mean(squared)))
        boot[arm] = np.sqrt(np.einsum("bi,ij,bj->b", aw, squared, cw, optimize=True))
    return {
        "blocks": table,
        "swap_A_at_fixed_C": dict(zip(TAGS, (delta[1, :] - delta[0, :]).tolist())),
        "swap_C_at_fixed_A": dict(zip(TAGS, (delta[:, 1] - delta[:, 0]).tolist())),
        "diagonal_change": float(delta[1, 1] - delta[0, 0]),
        "difference_in_differences": float(delta[1, 1] - delta[0, 1] - delta[1, 0] + delta[0, 0]),
        "excluded": excluded,
        "combined": {
            "A_counts": dict(zip(TAGS, a_sizes)), "C_counts": dict(zip(TAGS, c_sizes)),
            "cells_per_arm": sum(a_sizes) * sum(c_sizes), "RMSE": rmse,
            "primary_nu4_difference": rmse["phase-only"] - rmse["full"],
            "percentile_95_interval": np.quantile(boot["phase-only"] - boot["full"],
                                                  [0.025, 0.975]).tolist(),
        },
    }


def write_figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axis = plt.subplots(figsize=(6.7, 4.5), layout="constrained")
    values = np.array([block["primary_nu4_difference"] * 1e6
                       for block in summary["blocks"].values()]).reshape(2, 2)
    limit = max(abs(values).max(), 1.0)
    axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for i, a in enumerate(TAGS):
        for j, c in enumerate(TAGS):
            source = summary["blocks"][f"{a} A × {c} C"]["source"]
            color = "white" if abs(values[i, j]) > 0.70 * limit else "#19222b"
            axis.text(j, i, f"{values[i, j]:+.3f}\n{source} endpoints", color=color,
                      ha="center", va="center", fontsize=12)
    axis.set(xticks=[0, 1], xticklabels=["Archived C", "Fresh C"],
             yticks=[0, 1], yticklabels=["Archived A", "Fresh A"],
             xlabel="Held-out observation cohort", ylabel="Known-physics calibration cohort")
    axis.set_title("Phase-only minus full diffusion RMSE (×10⁻⁶)\n0.5% calibration noise, 2% C noise")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(output):
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root.")
    output = output.resolve()
    for protected in (ROOT / "docs", ROOT / ".git", *(ROOT / name for name in STUDIES)):
        if output == protected or protected in output.parents:
            raise RuntimeError(f"Choose an output directory outside {protected.name}/.")
    preserved = check_preservation()
    study_files = verify_studies()
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Use float64 CPU execution.")

    output.mkdir(parents=True, exist_ok=True)
    saved = json.loads((SAVED / "fits.json").read_text())
    parent_summary = json.loads((SAVED / "summary.json").read_text())
    archive = json.loads((ROOT / "docs/stage9_results.json").read_text())
    ctx_a, ctx_c = context(archive, "continuum_A"), context(archive, "continuum_C", "8")
    coefficients, observations, references = verify_saved_inputs(saved, ctx_a, ctx_c)
    verify_diagonals(coefficients, references, parent_summary)
    start = archive["protocol"]["main_start"][:2]
    config = {
        "base_commit": BASE, "protocol_commit": PROTOCOL_COMMIT,
        "protocol_sha256": hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "parent_fits_sha256": hashlib.sha256((SAVED / "fits.json").read_bytes()).hexdigest(),
        "A_ids": A_SEEDS, "C_ids": C_SEEDS, "bootstrap_draws": DRAWS, "bootstrap_seeds": BOOT_SEEDS,
        "truth_v_nu4": TRUTH.tolist(), "start_v_log_nu4": start,
        "grid_points": ctx_c["n"], "rk4_steps": ctx_c["steps"], "rk4_dt": ctx_c["dt"],
        "C_sensor_indices": np.asarray(ctx_c["sensors"]).tolist(),
        "C_times": (np.asarray(ctx_c["ti"]) * ctx_c["dt"]).tolist(),
        "calibration_noise_fraction": 0.005, "C_noise_fraction": 0.02,
    }
    atomic_json(output / "config.json", config)
    print("Saved array hashes, coefficient endpoints, disjoint IDs, and diagonal metrics verified.",
          flush=True)

    fitter = Fitter(ctx_c)
    started = perf_counter()
    blocks = {(tag, tag): coefficients[tag] for tag in TAGS}
    new = {}
    for a, c in [("archived", "fresh"), ("fresh", "archived")]:
        block = fit_crossing(fitter, coefficients[a], observations[c], start)
        blocks[a, c] = block
        new[f"{a} A × {c} C"] = block
        print(f"Completed {a} A × {c} C.", flush=True)
    atomic_json(output / "new_fits.json", {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "jax": jax.__version__, "jaxlib": jax.lib.__version__,
                        "numpy": np.__version__, "backend": jax.default_backend()},
        "preserved_v1_files": preserved, "preserved_parent_files": study_files,
        "new_block_seconds": perf_counter() - started, "new_blocks": new,
    })
    summary = analyze(blocks, references)
    atomic_json(output / "summary.json", summary)
    write_figure(summary, output / "crossings.png")
    print(f"Results written to {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
