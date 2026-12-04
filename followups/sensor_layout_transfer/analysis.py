"""Analyze the paired layout comparison on one common rectangular grid."""

import numpy as np

from followups.calibration_noise_pilot.analysis import bootstrap_weights, counts, estimates, metrics
from followups.independent_diffusion_replication.run import ARMS, TRUTH, physical_decomposition

ROBUST = "robust_noise_weighted"
JOINT = "joint_E"
LAYOUTS = (ROBUST, JOINT)


def summarize(config, grids, m1):
    a_ids, c_ids = config["A_ids"], config["C_seeds"]
    failed_cells = [
        {"layout": layout, "arm": arm, "A_id": a_id, "C_id": fit["observation_seed"]}
        for layout in LAYOUTS for arm in ARMS for a_id in a_ids
        for fit in grids[layout][arm][a_id] if not fit["passed"]
    ]
    excluded_a = {cell["A_id"] for cell in failed_cells}
    common_a = [a_id for a_id in a_ids if a_id not in excluded_a]
    m1_failed = {
        layout: [fit["observation_seed"] for fit in m1[layout] if not fit["passed"]]
        for layout in LAYOUTS
    }
    m1_valid = [i for i, c_id in enumerate(c_ids)
                if all(c_id not in m1_failed[layout] for layout in LAYOUTS)]
    common_cells = len(common_a) * len(c_ids)
    diagnostics = {}
    for layout in LAYOUTS:
        diagnostics[layout] = {}
        for arm in ARMS:
            fits = [fit for row in grids[layout][arm].values() for fit in row]
            fit_counts = counts(fits)
            diagnostics[layout][arm] = {
                **fit_counts,
                "converged_excluded_from_primary": len(fits) - fit_counts["failed"] - common_cells,
            }
        diagnostics[layout]["M1"] = {
            **counts(m1[layout]),
            "failed_C_ids": m1_failed[layout],
            "converged_excluded_from_secondary": sum(
                fit["passed"] and i not in m1_valid for i, fit in enumerate(m1[layout])
            ),
        }

    result = {
        "attempted_A_ids": a_ids, "attempted_C_ids": c_ids,
        "inherited_excluded_A_id": config["inherited_excluded_A_id"],
        "common_A_ids": common_a, "common_C_ids": c_ids if common_a else [],
        "common_cells_per_arm_layout": common_cells,
        "excluded_cells_per_arm_layout": len(a_ids) * len(c_ids) - common_cells,
        "excluded_A_ids_due_to_downstream_failure": sorted(excluded_a),
        "failed_cells": failed_cells, "diagnostics": diagnostics,
        "M1_common_C_ids": [c_ids[i] for i in m1_valid],
        "layouts": {}, "placement_contrast": None,
    }
    if not common_a:
        return result

    spec = config["bootstrap"]
    w_a = bootstrap_weights(spec["seeds"]["A"], spec["draws"], len(common_a))
    w_c = bootstrap_weights(spec["seeds"]["C"], spec["draws"], len(c_ids))
    draws, point_differences = {}, {}

    for layout in LAYOUTS:
        fits = {arm: np.array([estimates(grids[layout][arm][i]) for i in common_a]) for arm in ARMS}
        physical = {arm: metrics(values, TRUTH) for arm, values in fits.items()}
        rmse_draws = {}
        for arm, values in fits.items():
            squares = (values[:, :, 1] - TRUTH[1])**2
            rmse_draws[arm] = np.sqrt(np.einsum("bi,ij,bj->b", w_a, squares, w_c, optimize=True))
        point_differences[layout] = physical["phase-only"]["nu4"]["rmse"] - physical["full"]["nu4"]["rmse"]
        draws[layout] = rmse_draws["phase-only"] - rmse_draws["full"]

        secondary = None
        if m1_valid:
            m1_metrics = metrics(estimates([m1[layout][i] for i in m1_valid]), TRUTH)
            restricted = {arm: metrics(values[:, m1_valid], TRUTH) for arm, values in fits.items()}
            secondary = {
                "M1": m1_metrics, **restricted,
                "arm_minus_M1_rmse": {
                    arm: {p: restricted[arm][p]["rmse"] - m1_metrics[p]["rmse"] for p in ("nu4", "v")}
                    for arm in ARMS
                },
            }

        result["layouts"][layout] = {
            "physical_metrics": physical,
            "D": contrast(point_differences[layout], draws[layout]),
            "nu4_mse_decomposition": physical_decomposition(fits),
            "M1_comparison": secondary,
        }
    result["placement_contrast"] = contrast(point_differences[JOINT] - point_differences[ROBUST],
                                            draws[JOINT] - draws[ROBUST])
    return result


def contrast(point, draws):
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"rmse_difference": point, "paired_95_percentile_interval": interval,
            "sign": "negative" if interval[1] < 0 else "positive" if interval[0] > 0 else "unresolved"}


def make_figure(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (absolute, paired) = plt.subplots(1, 2, figsize=(10.4, 3.1), layout="constrained")
    colors = {"phase-only": "#00796b", "full": "#4c5bc4"}
    labels = {ROBUST: "robust_noise_weighted", JOINT: "joint_E"}
    ys = np.arange(len(LAYOUTS))
    for arm, offset in (("phase-only", -.15), ("full", .15)):
        errors = [1e6 * summary["layouts"][layout]["physical_metrics"][arm]["nu4"]["rmse"]
                  for layout in LAYOUTS]
        absolute.barh(ys + offset, errors, height=.26, label=arm.capitalize(), color=colors[arm])
    absolute.set(yticks=ys, yticklabels=[labels[layout] for layout in LAYOUTS],
                 xlabel=r"Physical $\nu_4$ RMSE ($\times 10^{-6}$)")
    absolute.invert_yaxis()
    absolute.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncols=2)
    rows = [summary["layouts"][layout]["D"] for layout in LAYOUTS] + [summary["placement_contrast"]]
    for i, row in enumerate(rows):
        lo, hi = 1e6 * np.asarray(row["paired_95_percentile_interval"])
        paired.hlines(i, lo, hi, color="#263a57", lw=2)
        paired.plot(1e6 * row["rmse_difference"], i, "o", color="#263a57")
    paired.axvline(0, color=".4", lw=1, ls="--")
    paired.set(yticks=range(3), yticklabels=["D(robust)", "D(joint_E)", "joint_E − robust"],
               xlabel=r"RMSE difference ($\times 10^{-6}$)")
    paired.invert_yaxis()
    for ax in (absolute, paired):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
