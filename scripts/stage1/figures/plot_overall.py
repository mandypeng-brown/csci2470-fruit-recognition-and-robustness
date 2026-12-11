"""Reproduce the two presentation figures with Python and Matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[3]
MODELS = ["CLIP zero-shot", "CLIP linear", "SigLIP 2 zero-shot", "SigLIP 2 linear", "DINOv3 linear"]
KEYS = ["clip_zero_shot", "clip_linear", "siglip2_zero_shot", "siglip2_linear", "dinov3_linear"]


def stage_one():
    with (OUT / "results" / "summary.csv").open() as file:
        rows = {row["model"]: row for row in csv.DictReader(file)}
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    y = np.arange(len(KEYS))
    metrics = [("mAP", "mAP", -.16, "#89CFF0"), ("macro_F1", "Macro-F1", .16, "#FFB6C1")]
    for field, label, offset, color in metrics:
        values = [float(rows[key][field + "_mean"]) for key in KEYS]
        bars = ax.barh(y + offset, values, height=.28, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10, color="black")
    ax.set_yticks(y, MODELS)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Mean score across 5 grouped folds (691 paintings)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.16)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False)
    fig.suptitle("stage1 results")
    fig.savefig(OUT / "results" / "stage1" / "figures" / "stage1_plot.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    stage_one()
