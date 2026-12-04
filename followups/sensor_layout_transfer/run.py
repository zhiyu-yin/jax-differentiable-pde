"""Reproduce the frozen N=32 sensor-layout transfer experiment on CPU."""

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from experiments.stage9_model_discrepancy import context
from followups.calibration_noise_pilot.run import Fitter, check_preservation, recover
from followups.crossed_cohort_diagnostic.run import check_fit_pairing
from followups.independent_diffusion_replication.audit_seeds import seed_ids
from followups.independent_diffusion_replication.run import ARMS, compressed_text, fit_arm
from src.identifiability import atomic_json
from src.robust_design import frozen_hash

from .analysis import JOINT, LAYOUTS, ROBUST, make_figure, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_COMMIT = "0ab27801f5e49ebd7b2dc48feafcd1195b461bd9"
PARENT = ROOT / "followups/independent_diffusion_replication/results"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_protocol(config):
    for name in ("protocol.md", "protocol.json"):
        path = (HERE / name).relative_to(ROOT)
        committed = subprocess.check_output(["git", "show", f"{PROTOCOL_COMMIT}:{path}"])
        if committed != (ROOT / path).read_bytes():
            raise RuntimeError(f"Frozen protocol changed: {path}")
    base = config["base_commit"]
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", base, "docs", "followups"], text=True
    ).splitlines()
    archives = [name for name in names if name.endswith(".json")]
    audit = config["seed_audit"]
    prior = set(audit["source_only_prior_seeds"])
    for name in archives:
        prior.update(seed_ids(json.loads(subprocess.check_output(["git", "show", f"{base}:{name}"]))))
    c_ids = config["C_seeds"]
    proposed = c_ids + list(config["bootstrap"]["seeds"].values())
    if (len(c_ids) != 80 or len(proposed) != len(set(proposed))
            or len(archives) != audit["archived_json_files"] or len(prior) != audit["prior_seed_integers"]
            or sorted(prior.intersection(proposed)) != audit["collisions"]):
        raise RuntimeError("The frozen seed audit did not reproduce.")


def archived_calibrations(config):
    for name, expected in config["parent_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise RuntimeError(f"Parent archive mismatch: {name}")
    parent_summary = json.loads((PARENT / "summary.json").read_bytes())
    common_a = config["A_ids"]
    excluded = config["inherited_excluded_A_id"]
    if not (len(common_a) == 79 and common_a == parent_summary["common_accepted_A_ids"]
            == parent_summary["primary_A_ids"] and parent_summary["excluded_A_rows"] == [
                {"A_seed": excluded, "rejected_calibrations": {"full": "failed_start"},
                 "failed_downstream_C_ids": {}}
            ]):
        raise RuntimeError("The parent common calibration IDs or exclusion changed.")
    with gzip.open(PARENT / "inputs_calibration_m1.json.gz", "rt") as stream:
        inputs = json.load(stream)
    a_hashes = {}
    for row in inputs["A_observations"]:
        if frozen_hash(row["observations"]) != row["observation_hash"]:
            raise RuntimeError(f"Corrupt archived A observations at ID {row['seed']}.")
        a_hashes[row["seed"]] = row["observation_hash"]

    calibrations = {}
    for arm in ARMS:
        rows = {row["seed"]: row for row in inputs["calibration"][arm]}
        calibrations[arm] = [rows[seed] for seed in common_a]
        for row in calibrations[arm]:
            pair = row["coefficient_pair"]
            chosen = row["attempts"][row["selected_start_index"]]
            if (row["status"] != "accepted" or a_hashes[row["seed"]] != row["observation_hash"]
                    or not chosen["passed"] or pair != chosen["parameters"]
                    or not np.isfinite(pair).all() or (arm == "phase-only" and pair[1] != 1.0)):
                raise RuntimeError(f"Invalid archived {arm} coefficients at A ID {row['seed']}.")
    return calibrations, inputs["C_observations"][0]["noise"]


def layout_contexts(config):
    archives = {stage: json.loads((ROOT / f"docs/stage{stage}_results.json").read_bytes())
                for stage in (7, 8, 9)}
    stage9 = archives[9]
    selections = archives[8]["frozen"]["selected"]["8"]
    contexts = {}
    for layout in LAYOUTS:
        design = selections[layout]
        confirming = stage9["protocol"]["designs"]["8"] if layout == ROBUST else archives[7]["selected"]["8"][JOINT]
        expected = {"sensor_indices": config["layout_sensor_indices"][layout], "times": config["observation_times"]}
        for key, value in expected.items():
            if design[key] != value or confirming[key] != value:
                raise RuntimeError(f"Archived layout mismatch: {layout} {key}")
        archive = deepcopy(stage9) if layout == JOINT else stage9
        if layout == JOINT:
            archive["protocol"]["designs"]["8"] = design
        ctx = context(archive, "continuum_C", "8", config["N"])
        if list(ctx["truth_parameters"]) != config["truth_v_nu4"]:
            raise RuntimeError("The inherited field C truth changed.")
        contexts[layout] = ctx
    if not np.array_equal(contexts[ROBUST]["ti"], contexts[JOINT]["ti"]):
        raise RuntimeError("The two time masks differ.")
    return contexts, stage9["protocol"]["main_start"][:2]


def generate_observations(config, contexts, parent_noise):
    clean = {layout: np.asarray(contexts[layout]["clean"]) for layout in LAYOUTS}
    rms = {layout: float(np.sqrt(np.mean(values[1:]**2))) for layout, values in clean.items()}
    sigma = config["C_noise_fraction_robust"] * rms[ROBUST]
    if not np.isclose(sigma, parent_noise["sigma_abs"], atol=1e-15, rtol=0):
        raise RuntimeError("The absolute SD differs from the parent robust-layout SD.")
    sensors = config["layout_sensor_indices"]
    shared = sorted(set(sensors[ROBUST]) & set(sensors[JOINT]))
    shared_columns = {layout: [sensors[layout].index(i) for i in shared] for layout in LAYOUTS}
    if not np.array_equal(clean[ROBUST][:, shared_columns[ROBUST]],
                          clean[JOINT][:, shared_columns[JOINT]]):
        raise RuntimeError("Shared sensors have different clean C values.")

    def draw(seed):
        key = jax.random.PRNGKey(seed, impl="threefry2x32")
        return jax.random.normal(key, (2, config["N"]), dtype=jnp.float64)

    full_noise = sigma * np.asarray(jax.vmap(draw)(jnp.asarray(config["C_seeds"])))
    observations = {layout: [] for layout in LAYOUTS}
    full_hashes = {}
    for seed, noise in zip(config["C_seeds"], full_noise):
        full_hashes[str(seed)] = frozen_hash(noise.tolist())
        for layout in LAYOUTS:
            observed = clean[layout].copy()
            observed[1:] += noise[:, sensors[layout]]
            values = observed.tolist()
            observations[layout].append({"seed": seed, "observations": values, "hash": frozen_hash(values)})
        first, second = [observations[layout][-1]["observations"] for layout in LAYOUTS]
        if not np.array_equal(np.asarray(first)[:, shared_columns[ROBUST]],
                              np.asarray(second)[:, shared_columns[JOINT]]):
            raise RuntimeError(f"Shared observations differ for C ID {seed}.")

    noise_summary = {
        "SD_absolute": sigma, "clean_positive_time_RMS": rms,
        "relative_SD": {layout: sigma / rms[layout] for layout in LAYOUTS},
        "shared_grid_indices": shared, "full_grid_noise_hashes": full_hashes,
    }
    return observations, noise_summary, full_noise


def run(output):
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the repository root.")
    config = json.loads((HERE / "protocol.json").read_bytes())
    audit_protocol(config)
    preserved = check_preservation()
    calibration, parent_noise = archived_calibrations(config)
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Use float64 CPU execution.")
    started = perf_counter()
    contexts, start = layout_contexts(config)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    observations, noise_summary, full_noise = generate_observations(config, contexts, parent_noise)
    with compressed_text(output / "observations.json.gz") as stream:
        json.dump({"layouts": observations, "positive_time_full_grid_noise": full_noise.tolist()},
                  stream, allow_nan=False, separators=(",", ":"))

    grids, m1 = {}, {}
    for layout in LAYOUTS:
        fitter, c = Fitter(contexts[layout]), observations[layout]
        m1[layout] = recover(fitter, c, [[1., 1.]], start)[0]
        check_fit_pairing(m1[layout], c)
        grids[layout] = {
            arm: fit_arm(f"{layout} {arm}", calibration[arm], fitter, c, start,
                         output / f"{layout}-{arm}.jsonl.gz")
            for arm in ARMS
        }
    atomic_json(output / "M1.json", m1)
    summary = summarize(config, grids, m1)
    summary["noise"] = noise_summary
    summary["verification"] = {
        "base_commit": config["base_commit"], "protocol_commit": PROTOCOL_COMMIT,
        "protocol_json_sha256": sha256(HERE / "protocol.json"),
        "parent_sha256": config["parent_sha256"], "v1_preserved_files": preserved,
        "platform": platform.platform(), "python": platform.python_version(),
        "jax": jax.__version__, "jaxlib": jax.lib.__version__, "numpy": np.__version__,
        "backend": jax.default_backend(), "elapsed_seconds": perf_counter() - started,
    }
    atomic_json(output / "summary.json", summary)
    if summary["layouts"]:
        make_figure(summary, output / "comparison.png")
    print(f"Completed the frozen study. Results written to {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new results directory.")
    run(parser.parse_args().output_dir)
