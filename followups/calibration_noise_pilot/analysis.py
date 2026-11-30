"""Summarize physical errors and paired comparisons in the crossed pilot."""

import os
from tempfile import TemporaryDirectory

import numpy as np


PARAMETERS = ("v", "nu4")
REFERENCES = ("M1", "frozen M5")


def estimates(fits):
    return np.asarray([fit["parameters"] for fit in fits])


def metrics(values, truth):
    error = values.reshape(-1, 2) - truth
    return {
        name: {
            "signed_bias": float(np.mean(error[:, i])),
            "sd": float(np.std(error[:, i])),
            "rmse": float(np.sqrt(np.mean(error[:, i] ** 2))),
            "mean_absolute_relative_error_percent": float(100 * np.mean(np.abs(error[:, i] / truth[i]))),
        }
        for i, name in enumerate(PARAMETERS)
    }


def counts(fits):
    return {
        "attempted": len(fits),
        "failed": sum(not fit["passed"] for fit in fits),
        "nonfinite": sum(fit["status"] == "nonfinite" for fit in fits),
        "nonstationary": sum(fit["status"] == "nonstationary" for fit in fits),
        "converged_at_bound": sum(fit["passed"] and any(fit["at_bound"]) for fit in fits),
        "continued": sum(fit["continued"] for fit in fits),
    }


def bootstrap_weights(seed, draws, size):
    generator = np.random.default_rng(seed)
    indices = generator.integers(size, size=(draws, size))
    return np.array([np.bincount(row, minlength=size) / size for row in indices])


def coefficient_stats(rows):
    selected = [row for row in rows if row["status"] == "accepted"]
    if not selected:
        return None
    values = np.array([row["coefficient_pair"] for row in selected])
    varying = len(values) > 1
    correlation = (
        float(np.corrcoef(values.T)[0, 1])
        if varying and np.all(np.ptp(values, axis=0) > 0) else None
    )
    return {
        "mean_c3_c6": values.mean(axis=0).tolist(),
        "sample_sd_c3_c6": values.std(axis=0, ddof=1).tolist() if varying else None,
        "min_c3_c6": values.min(axis=0).tolist(), "max_c3_c6": values.max(axis=0).tolist(),
        "correlation": correlation,
        "selected_at_bound": sum(any(row["attempts"][row["selected_start_index"]]["at_bound"]) for row in selected),
    }


def summarize(results, config):
    truth = np.asarray(config["true_v_nu4"])
    bootstrap = config["bootstrap"]
    baseline = {name: estimates(results["baselines"][name]) for name in REFERENCES}
    baseline_metrics = {name: metrics(values, truth) for name, values in baseline.items()}
    n_c = len(results["downstream_observations"])
    c_weights = bootstrap_weights(bootstrap["C_seed"], bootstrap["draws"], n_c)
    baseline_boot = {
        name: np.sqrt(c_weights @ (values[:, 1] - truth[1]) ** 2) for name, values in baseline.items()
    }
    levels = {}
    for level, rows in results["calibrations"].items():
        complete = [
            row for row in rows
            if len(row.get("downstream", [])) == n_c and all(fit["passed"] for fit in row["downstream"])
        ]
        attempted = [fit for row in rows for fit in row.get("downstream", [])]
        starts = [fit for row in rows for fit in row["attempts"]]
        info = {
            "calibration_datasets": len(rows),
            "calibration_datasets_rejected": sum(row["status"] != "accepted" for row in rows),
            "calibration_datasets_failed_start": sum(row["status"] == "failed_start" for row in rows),
            "calibration_datasets_disagreeing": sum(row["status"] == "multistart_disagreement" for row in rows),
            "calibration_starts": counts(starts),
            "calibration_coefficients": coefficient_stats(rows),
            "downstream_fits": counts(attempted),
            "unattempted_downstream_cells": len(rows) * n_c - len(attempted),
            "effective_calibration_ids": len(complete),
            "effective_observation_ids": n_c if complete else 0,
            "summarized_cells": len(complete) * n_c,
            "excluded_calibration_seeds": [row["seed"] for row in rows if row not in complete],
            "metrics": None,
            "comparison": {},
        }
        levels[level] = info
        if not complete:
            continue

        values = np.array([estimates(row["downstream"]) for row in complete])
        info["metrics"] = metrics(values, truth)
        info["nu4_dispersion"] = {
            "calibration_sd_at_fixed_C": float(np.sqrt(np.mean(np.var(values[:, :, 1], axis=0)))),
            "C_sd_at_fixed_calibration": float(np.sqrt(np.mean(np.var(values[:, :, 1], axis=1)))),
            "rms_shift_from_frozen_M5": float(np.sqrt(np.mean((values[:, :, 1] - baseline["frozen M5"][None, :, 1]) ** 2))),
        }
        n_a = len(complete)
        a_weights = np.ones((bootstrap["draws"], 1)) if n_a == 1 else bootstrap_weights(
            bootstrap["A_seeds"][level], bootstrap["draws"], n_a
        )
        squares = (values[:, :, 1] - truth[1]) ** 2
        recalibrated_boot = np.sqrt(np.einsum("bi,ij,bj->b", a_weights, squares, c_weights, optimize=True))
        for name in REFERENCES:
            base_rmse = baseline_metrics[name]["nu4"]["rmse"]
            delta = info["metrics"]["nu4"]["rmse"] - base_rmse
            interval = np.quantile(recalibrated_boot - baseline_boot[name], [0.025, 0.975])
            info["comparison"][name] = {
                "delta_rmse": delta,
                "relative_rmse_change_percent": 100 * delta / base_rmse,
                "percentile_95_interval": interval.tolist(),
                "interpretation": "lower RMSE" if interval[1] < 0 else
                                  "higher RMSE" if interval[0] > 0 else "inconclusive",
            }
    return {
        "baseline_metrics": baseline_metrics,
        "baseline_diagnostics": {name: counts(results["baselines"][name]) for name in REFERENCES},
        "levels": levels,
    }


def make_figure(summary, levels, destination):
    with TemporaryDirectory(prefix="calibration-pilot-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        from matplotlib import pyplot as plt

        fig, (coeff_ax, rmse_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        colors = {"0%": "#333333", "0.5%": "#176B87", "2%": "#BD5E22"}
        for level, rows in levels.items():
            pairs = np.array([row["coefficient_pair"] for row in rows if row["status"] == "accepted"])
            if pairs.size:
                coeff_ax.scatter(pairs[:, 0], pairs[:, 1], label=level, color=colors[level],
                                 alpha=0.78, edgecolors="white", linewidth=0.4,
                                 marker="D" if level == "0%" else "o",
                                 zorder=3 if level == "0%" else 2)
        coeff_ax.set(xlabel=r"Calibrated $c_3$", ylabel=r"Calibrated $c_6$",
                     title="Known-physics calibration A")
        coeff_ax.legend(title="Calibration noise", frameon=False)
        rmse_ax.axhline(0, color="0.55", linewidth=1)
        for reference, color, offset in [("M1", "#176B87", -0.10), ("frozen M5", "#BD5E22", 0.10)]:
            first = True
            for i, info in enumerate(summary["levels"].values()):
                if reference not in info["comparison"]:
                    continue
                comparison = info["comparison"][reference]
                delta = 1e6 * comparison["delta_rmse"]
                low, high = np.asarray(comparison["percentile_95_interval"]) * 1e6
                rmse_ax.vlines(i + offset, low, high, color=color)
                rmse_ax.scatter(i + offset, delta, color=color, label=f"vs {reference}" if first else None)
                first = False
        rmse_ax.set(xticks=list(range(len(levels))), xticklabels=list(levels),
                    xlabel="Calibration noise (% of clean RMS)",
                    ylabel=r"Recalibrated minus reference $\nu_4$ RMSE ($\times 10^{-6}$)",
                    title="Paired RMSE changes on held-out C")
        rmse_ax.legend(loc="upper left", frameon=False)
        fig.suptitle("N32 calibration-noise pilot")
        fig.savefig(destination, dpi=160, metadata={"Software": "Calibration-noise pilot"})
        plt.close(fig)
