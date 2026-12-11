"""Plot the reported frozen-model effects for misleading fruit words."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = Path(__file__).resolve().parents[3] / "results" / "stage2"
models = {"clip_zero_shot": "CLIP zero-shot", "clip_linear": "CLIP linear",
          "siglip2_zero_shot": "SigLIP 2 zero-shot", "siglip2_linear": "SigLIP 2 linear",
          "dinov3_linear": "DINOv3 linear"}
with (results / "bootstrap" / "effects_ci.csv").open() as file:
    data = {(r["model"], r["option"]): r for r in csv.DictReader(file)
            if r["source"] == "frozen" and r["effect"] in
            {"attack word (absent fruit)", "patch attack word (absent fruit)"}}

fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
for option, offset, label, fill, edge, marker in [
    ("C", -.17, "Word below painting", "#89CFF0", "#476a7e", "o"),
    ("D", .17, "Word on painting", "#FFB6C1", "#87616b", "D"),
]:
    for i, model in enumerate(models):
        row = data[model, option]
        v, lo, hi = [100 * float(row[key]) for key in ("estimate", "ci_low", "ci_high")]
        assert lo <= v <= hi
        y = i + offset
        ax.errorbar(v, y, xerr=[[v-lo], [hi-v]], fmt=marker, markersize=8,
                    markerfacecolor=fill, markeredgecolor=edge, ecolor=edge, capsize=4,
                    label=label if i == 0 else None)
        ax.text(hi + .8, y, f"{v:+.1f}", va="center", color="black", fontsize=10)
ax.axvline(0, linestyle="--", color="#888888", linewidth=.9)
ax.set_yticks(range(len(models)), models.values())
ax.set_ylim(4.5, -.55)
ax.set_xlim(-5, 54)
ax.set_xlabel("Change in false-positive rate vs. matched blank control (percentage points)")
ax.set_title("stage2 frozen model results", pad=12)
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
ax.spines[["right","top","left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(.5,-.17), ncol=2, frameon=False,
          title="Points show estimated effects; whiskers show 95% confidence intervals")
fig.savefig(results / "figures" / "stage2_word_positions.png", dpi=240)
