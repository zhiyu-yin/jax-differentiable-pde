"""Plot how each reading contributes to local diffusion sensitivity and bias."""

import numpy as np


def make_figure(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference = "#4564a7"
    phase = "#138371"
    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row",
                             figsize=(13, 6.8), layout="constrained")
    quantities = ("whitened_q_after_v", "first_order_physical_nu4_shift_contribution")
    for j, (name, layout) in enumerate(data["layouts"].items()):
        readings = layout["readings"]
        x = np.arange(len(readings))
        labels = [f"{reading['sensor_index']}" for reading in readings]
        arms = layout["arms"]
        axes[0, j].set_title(name)
        for i, (quantity, scale) in enumerate(zip(quantities, (1, 1e6))):
            ax = axes[i, j]
            for arm, offset, color, label in (("M1", -.19, reference, "M1"),
                                               ("phase-only", .19, phase, "Phase-only mean")):
                values = [row["readouts"][quantity] for row in arms[arm]["per_calibration"]]
                ax.bar(x + offset, scale * np.mean(values, axis=0), .34, color=color, label=label)
            ax.axhline(0, color="#333333", lw=.8)
            ax.axvline(7.5, color="#747e87", lw=.8, ls="--")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#ced4da", alpha=.55)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1, j].set_xticks(x, labels)
        axes[1, j].set_xlabel(f"Grid index at t = {readings[0]['time']:g}"
                               f"                        Grid index at t = {readings[-1]['time']:g}")
    axes[0, 0].set_ylabel("Whitened diffusion sensitivity\nafter removing velocity")
    axes[1, 0].set_ylabel(r"Contribution to linear $\nu_4$ shift ($\times 10^{-6}$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
