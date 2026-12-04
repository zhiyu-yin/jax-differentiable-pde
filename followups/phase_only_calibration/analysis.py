"""Common-ID RMSE comparisons and paired intervals for both physical endpoints."""

import numpy as np

from followups.calibration_noise_pilot.analysis import (
    PARAMETERS, bootstrap_weights, coefficient_stats, counts, estimates, metrics,
)


CALIBRATED = ("phase-only", "damping-only", "full")
COMPARISONS = (
    ("nu4", "phase-only", "full"),
    ("v", "phase-only", "M1"),
    ("nu4", "phase-only", "M1"),
    ("v", "phase-only", "full"),
    ("v", "full", "M1"),
)


def arm_diagnostics(rows, n_c):
    accepted = [row for row in rows if row["status"] == "accepted"]
    c_fits = [fit for row in rows for fit in row.get("downstream", [])]
    return {
        "calibration_attempted": len(rows),
        "calibration_accepted": len(accepted),
        "calibration_acceptance_rate": len(accepted) / len(rows),
        "calibration_failed_start": sum(row["status"] == "failed_start" for row in rows),
        "calibration_multistart_disagreement": sum(row["status"] == "multistart_disagreement" for row in rows),
        "calibration_starts": counts([fit for row in rows for fit in row["attempts"]]),
        "coefficient_stats": coefficient_stats(rows),
        "downstream": counts(c_fits),
        "withheld_C_cells": len(rows) * n_c - len(c_fits),
        "complete_C_rows": sum(is_complete(row, n_c) for row in rows),
    }


def is_complete(row, n_c):
    fits = row.get("downstream", [])
    return row["status"] == "accepted" and len(fits) == n_c and all(fit["passed"] for fit in fits)


def summarize(results, config):
    truth = np.asarray(config["truth_v_nu4"])
    bootstrap = config["bootstrap"]
    draws = bootstrap["draws"]
    c_weights = {
        tag: bootstrap_weights(bootstrap["observation_seeds"][tag], draws, len(stream["observations"]))
        for tag, stream in results["C_streams"].items()
    }
    summaries = {}
    for label, data in results["cohorts"].items():
        stream = results["C_streams"][data["C_stream"]]
        arms = data["calibrated_arms"]
        n_c = len(stream["observations"])
        row_by_id = {name: {row["seed"]: row for row in arms[name]} for name in CALIBRATED}
        accepted = [
            row["seed"] for row in data["A"]
            if all(row_by_id[name][row["seed"]]["status"] == "accepted" for name in CALIBRATED)
        ]
        common = [
            seed for seed in accepted
            if all(is_complete(row_by_id[name][seed], n_c) for name in CALIBRATED)
        ]
        values = {name: estimates(fits) for name, fits in stream["references"].items()}
        summaries[label] = info = {
            "diagnostics": {name: arm_diagnostics(rows, n_c) for name, rows in arms.items()},
            "reference_diagnostics": {name: counts(fits) for name, fits in stream["references"].items()},
            "common_accepted_A_seeds": accepted,
            "common_complete_A_seeds": common,
            "effective_A_ids": len(common), "effective_C_ids": n_c,
            "metrics": {name: metrics(estimate, truth) for name, estimate in values.items()},
            "comparisons": [],
        }
        if not common:
            continue

        for name in CALIBRATED:
            values[name] = np.array([estimates(row_by_id[name][seed]["downstream"]) for seed in common])
        info["metrics"] = {name: metrics(estimate, truth) for name, estimate in values.items()}
        cw = c_weights[data["C_stream"]]
        aw = np.ones((draws, 1)) if len(common) == 1 else bootstrap_weights(
            bootstrap["calibration_seeds"][label], draws, len(common)
        )
        boot = {}
        for name, value in values.items():
            squared = (value - truth) ** 2
            mean = (np.einsum("bi,ijq,bj->bq", aw, squared, cw, optimize=True)
                    if value.ndim == 3 else cw @ squared)
            boot[name] = np.sqrt(mean)
        for parameter, arm, reference in COMPARISONS:
            index = PARAMETERS.index(parameter)
            first = info["metrics"][arm][parameter]["rmse"]
            second = info["metrics"][reference][parameter]["rmse"]
            low, high = np.quantile(boot[arm][:, index] - boot[reference][:, index], [0.025, 0.975])
            info["comparisons"].append({
                "parameter": parameter, "arm": arm, "reference": reference,
                "rmse_difference": first - second, "percentile_95_interval": [float(low), float(high)],
                "interpretation": "lower RMSE" if high < 0 else "higher RMSE" if low > 0 else "unresolved",
            })
    return summaries


def write_figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    comparisons = summary["fresh 0.5%"]["comparisons"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, parameter, scale, label in [
        (axes[0], "nu4", 1e6, r"Difference in $\nu_4$ RMSE ($\times 10^{-6}$)"),
        (axes[1], "v", 1e3, r"Difference in $v$ RMSE ($\times 10^{-3}$)"),
    ]:
        rows = [row for row in comparisons if row["parameter"] == parameter]
        names = []
        axis.axvline(0, color="0.55", linewidth=1)
        for index, row in enumerate(rows):
            point = row["rmse_difference"] * scale
            low, high = np.asarray(row["percentile_95_interval"]) * scale
            primary = (parameter, row["reference"]) in {("nu4", "full"), ("v", "M1")} and row["arm"] == "phase-only"
            color = "#176B87" if primary else "#696969"
            axis.hlines(index, low, high, color=color, linewidth=2)
            axis.scatter(point, index, color=color, zorder=3)
            names.append(f'{row["arm"]} − {row["reference"]}' + (" (primary)" if primary else ""))
        axis.set(yticks=range(len(names)), yticklabels=names, xlabel=label)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle("Fresh N32 cohort at 0.5% calibration noise\nPaired differences with 95% crossed-bootstrap intervals")
    fig.savefig(path, dpi=160)
    plt.close(fig)
