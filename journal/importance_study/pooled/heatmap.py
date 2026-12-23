"""Rebuild Figure 4 from cells.csv with the binary heatmap style."""

import csv
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import numpy as np


def luminance(rgb):
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb[:3]]
    return np.dot(linear, [0.2126, 0.7152, 0.0722])


folder = Path(__file__).resolve().parent
with (folder / "cells.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
cells = {(int(r["C"]), float(r["d"]), int(r["m"])): r for r in rows}
classes = [3, 4, 5]
accuracy = [1, 0.98, 0.95, 0.92, 0.90, 0.80, 0.70]
sizes = [10, 25, 50, 100, 250, 500, 1000]
assert len(cells) == len(rows) == len(classes) * len(accuracy) * len(sizes)
metrics = [("AE", "MAE"), ("KLD", "KLD"), ("gap", "absolute coverage gap"), ("width", "CI size")]
cmap = LinearSegmentedColormap.from_list("difference", ["#355FB3", "white", "#B33535"])
cmap.set_bad("#dedede")
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "mathtext.fontset": "cm"})
fig, axes = plt.subplots(4, 4, figsize=(24.6, 23.8), gridspec_kw={"width_ratios": [1, 1, 1, 0.027]})
fig.subplots_adjust(left=0.055, right=0.965, bottom=0.038, top=0.948, wspace=0.065, hspace=0.40)

for i, (metric, label) in enumerate(metrics):
    limit = max(abs(float(r[metric])) for r in rows if r["flag"] == "False")
    norm = Normalize(-limit, limit)
    for ax, c in zip(axes[i], classes):
        data = [[cells[c, d, m] for m in sizes] for d in accuracy]
        values = np.array([[float(r[metric]) if r["flag"] == "False" else np.nan for r in row] for row in data])
        image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        ax.set_xticks(range(len(sizes)), sizes, fontsize=14)
        ax.set_xlabel("test sample size", fontsize=16)
        ax.set_yticks(range(len(accuracy)), [f"{d:.2f}" for d in accuracy], fontsize=14)
        if c == classes[0]:
            ax.set_ylabel("accuracy", fontsize=16)
        else:
            ax.tick_params(left=False, labelleft=False)
        ax.set_title(f"$C = {c}$", fontsize=17)
        for (y, x), v in np.ndenumerate(values):
            text = "–" if np.isnan(v) else f"{v:.3f}"
            color = "white" if luminance(cmap(norm(v))) < 0.35 else "black"
            ax.text(x, y, text, ha="center", va="center", fontsize=14.5, color=color)
    middle = axes[i, 1].get_position()
    fig.text(
        middle.x0 + middle.width / 2,
        middle.y1 + 0.018,
        f"FS-UP-ACC minus Bayesian CC: {label}",
        fontsize=20,
        ha="center",
    )
    bar = fig.colorbar(image, cax=axes[i, 3])
    bar.ax.tick_params(labelsize=14)

fig.savefig(folder / "pooled.pdf", bbox_inches="tight", pad_inches=0.04)
