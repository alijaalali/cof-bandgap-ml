import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
MODELS_DIR = BASE / "data" / "processed"
FIGDIR = BASE / "figures_output"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "font.family": "serif", "pdf.fonttype": 42,
})

C1, C2, C3 = "#4C72B0", "#55A868", "#C44E52"

with open(MODELS_DIR / "combined_correction_and_chemistry_holdout_results.json") as f:
    results = json.load(f)

loo = results["leave_one_linkage_out"]["results"]
models = ["HistGradientBoosting", "SVR_RBF", "GaussianProcess"]
linkages = list(loo["HistGradientBoosting"]["full_features"].keys())
linkages_sorted = sorted(linkages, key=lambda k: -loo["HistGradientBoosting"]["full_features"][k]["n_held_out"])

fig, ax = plt.subplots(figsize=(6.5, 3.3))
x = np.arange(len(linkages_sorted))
w = 0.26
for i, (name, color) in enumerate(zip(models, [C1, C2, C3])):
    vals = [loo[name]["full_features"][k]["R2"] for k in linkages_sorted]
    ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=name)
labels = [f"{k}\n(n={loo['HistGradientBoosting']['full_features'][k]['n_held_out']})" for k in linkages_sorted]
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7)
ax.axhline(0, color="gray", linewidth=0.7)
ax.set_ylabel(r"$R^2$ (held-out linkage chemistry, full features)")
ax.legend(loc="lower right", frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIGDIR / "cross_model_leave_one_linkage_out.pdf")
fig.savefig(FIGDIR / "cross_model_leave_one_linkage_out.png", dpi=300)
plt.close(fig)

train = pd.read_csv(PROC / "train_core_cof_v5.csv")
family_sizes = train["family"].value_counts().values

fig, ax = plt.subplots(figsize=(4.3, 3.0))
bins = np.arange(0.5, family_sizes.max() + 1.5, 1)
ax.hist(family_sizes, bins=bins, color=C1, edgecolor="white")
ax.set_xlabel("Structures per chemical family")
ax.set_ylabel("Number of families")
median_size = np.median(family_sizes)
ax.axvline(median_size, color=C3, linestyle="--", linewidth=1.2,
           label=f"Median = {median_size:.0f}")
ax.legend(loc="upper right", frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIGDIR / "family_size_distribution.pdf")
fig.savefig(FIGDIR / "family_size_distribution.png", dpi=300)
plt.close(fig)

print("n families:", len(family_sizes), "median size:", median_size,
      "max:", family_sizes.max(), "n singleton families:", int((family_sizes == 1).sum()))
