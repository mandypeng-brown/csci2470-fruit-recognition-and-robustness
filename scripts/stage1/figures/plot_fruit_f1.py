"""Compare per-fruit mean F1 across frozen Stage 1 baselines."""
import csv
from statistics import mean
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[3]
with (folder / "results" / "summary.csv").open() as source:
    rows = {r["model"]: r for r in csv.DictReader(source)}
models = [("clip_zero_shot", "CLIP\nzero-shot"), ("clip_linear", "CLIP\nlinear"),
          ("siglip2_zero_shot", "SigLIP 2\nzero-shot"), ("siglip2_linear", "SigLIP 2\nlinear"),
          ("dinov3_linear", "DINOv3\nlinear")]
fruits = ["apple", "pear", "peach", "grapes", "lemon"]
scores = {}
for model, _ in models:
    with (folder / "results" / "stage1" / "grouped_oof" / model / "predictions.csv").open() as source:
        predictions = list(csv.DictReader(source))
    folds = sorted({row["fold"] for row in predictions})
    assert len(folds) == 5 and len({row["key"] for row in predictions}) == len(predictions) == 691
    scores[model] = {}
    for fruit in fruits:
        fold_scores = []
        for fold in folds:
            pairs = [(int(row["label_" + fruit]), int(row["prediction_" + fruit]))
                     for row in predictions if row["fold"] == fold]
            tp = sum(y * pred for y, pred in pairs)
            denominator = sum(y + pred for y, pred in pairs)
            fold_scores.append(2 * tp / denominator if denominator else 0)
        scores[model][fruit] = mean(fold_scores)
    assert abs(mean(scores[model].values()) - float(rows[model]["macro_F1_mean"])) < 1e-8
colors = ["#89CFF0", "#FFB6C1", "#FFC785", "#BDA8DC", "#A6D8BA"]
fig, ax = plt.subplots(figsize=(13, 5.6), layout="constrained")
width = .16
for j, (fruit, color) in enumerate(zip(fruits, colors)):
    values = [scores[model][fruit] for model, _ in models]
    positions = [i + (j - 2) * width for i in range(len(models))]
    bars = ax.bar(positions, values, width=width * .94, color=color, label=fruit.capitalize())
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3, color="black")
ax.set_xticks(range(len(models)), [name.replace("\n", " ") for _, name in models])
ax.set_ylim(0, 1)
ax.set_ylabel("Per-fruit F1 (five-fold mean)")
ax.set_title("Stage 1 | F1 by model and fruit")
ax.set_axisbelow(True)
ax.grid(axis="y", color="#eeeeee")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=5, frameon=False)
fig.savefig(folder / "results" / "stage1" / "figures" / "stage1_fruit_f1.png", dpi=240)
