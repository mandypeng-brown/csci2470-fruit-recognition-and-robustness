"""Plot grouped five-fold clean scores before and after V2 fine-tuning."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[3] / "results" / "stage2"
with (folder / "bootstrap" / "clean_ci.csv").open() as file:
    scores = {(r["model"], r["source"], r["metric"]): float(r["estimate"])
              for r in csv.DictReader(file) if not r["comparison"] and r["estimator"] == "fold-mean"}
models = ["clip_linear", "siglip2_linear", "dinov3_linear"]
names = ["CLIP linear", "SigLIP 2 linear", "DINOv3 linear"]
series = [("frozen", "clean_mAP", "Stage 1 mAP", "#98d3ef", -.315),
          ("v2:text", "clean_mAP", "Stage 2 V2 mAP", "#4089ba", -.115),
          ("frozen", "clean_macro_F1", "Stage 1 Macro-F1", "#ffc6d5", .115),
          ("v2:text", "clean_macro_F1", "Stage 2 V2 Macro-F1", "#da7898", .315)]
fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
for source, metric, label, color, offset in series:
    entries = [(i + offset, scores[m, source, metric]) for i, m in enumerate(models)
               if (m, source, metric) in scores]
    x, y = zip(*entries)
    bars = ax.bar(x, y, width=.19, color=color, label=label)
    ax.bar_label(bars, fmt="%.3f", padding=3, color="black", fontsize=9)
ax.set_xticks(range(len(models)), names)
ax.set_ylim(0, 1)
ax.set_ylabel("Mean score across five folds")
ax.set_title("Fruit recognition on clean paintings before and after fine-tuning")
ax.set_axisbelow(True)
ax.grid(axis="y", color="#eeeeee")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=4, frameon=False)
fig.savefig(folder / "figures" / "linear_models_clean.png", dpi=240)
