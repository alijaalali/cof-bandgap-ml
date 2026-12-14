import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15.2, 13.6))
ax.set_xlim(-0.4, 15.0)
ax.set_ylim(-0.4, 13.0)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"

PAD = 0.3


def box(xy, w, h, text, fc, ec="black", fontsize=12.5, fontweight="bold",
        textcolor="white", lw=1.8, boxstyle="round,pad=0.3,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.4)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=GRAY, lw=2.3, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=20,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=3, shrinkB=3)
    ax.add_patch(a)


# ---- Row 1: two datasets ----
y1 = 11.2
h1 = 1.4
_, _, w1, hh1, cx1, cy1 = box((0.4, y1), 6.8, h1,
    "Training: 216 CoRE-COF v5.0 structures\nreal DFT band gaps, 72 chemical families",
    BLUE, fontsize=13)
_, _, w2, hh2, cx2, cy2 = box((7.8, y1), 6.8, h1,
    "External test: 320 independently labeled\nstructures (98 CoRE-COF v5.0 + 222 CURATED-COF)",
    BLUE, fontsize=13)

# ---- Row 2: benchmark ----
y2 = 9.35
h2b = 1.3
_, _, w3, h3, cx3, cy3 = box((2.6, y2), 9.8, h2b,
    "16 regressor families benchmarked:\nin-distribution vs. external extrapolation",
    GRAY2, fontsize=14)

arrow((cx1, cy1 - h1 / 2 - PAD), (cx3 - 1.0, cy3 + h2b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx2, cy2 - h1 / 2 - PAD), (cx3 + 1.0, cy3 + h2b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Row 3: in-distribution vs collapse ----
y3 = 7.1
h3b = 1.5
_, _, w4, h4, cx4, cy4 = box((0.4, y3), 6.8, h3b,
    "In-distribution: R$^2$=0.609\n(matches prior single-model report)",
    GREEN, fontsize=13.5)
_, _, w5, h5, cx5, cy5 = box((7.8, y3), 6.8, h3b,
    "External: every model collapses\n($R^2$ as low as $-12.3$)",
    RED, fontsize=13.5)

arrow((cx3, cy3 - h2b / 2 - PAD), (cx4, cy4 + h3b / 2 + PAD))
arrow((cx3, cy3 - h2b / 2 - PAD), (cx5, cy5 + h3b / 2 + PAD))

# ---- Row 4: two mechanisms ----
y4 = 4.95
h4b = 1.5
_, _, w6, h6, cx6, cy6 = box((0.4, y4), 6.8, h4b,
    "Label-convention offset:\na single per-source constant\nhalves external MAE",
    GOLD, fontsize=13)
_, _, w7, h7, cx7, cy7 = box((7.8, y4), 6.8, h4b,
    "Structural/compositional-descriptor\noverfit: removing them roughly\ndoubles external $R^2$",
    GOLD, fontsize=13)

arrow((cx5 - 1.5, cy5 - h3b / 2 - PAD), (cx6, cy6 + h4b / 2 + PAD), connectionstyle="arc3,rad=0.08")
arrow((cx5 + 1.5, cy5 - h3b / 2 - PAD), (cx7, cy7 + h4b / 2 + PAD), connectionstyle="arc3,rad=-0.08")

# ---- Row 5: combined result ----
y5 = 2.8
h5b = 1.3
_, _, w8, h8, cx8, cy8 = box((2.6, y5), 9.8, h5b,
    "The two fixes do not compound (overlapping, not additive);\nstructural descriptors help within-database generalization instead",
    GRAY, fontsize=13)

arrow((cx6, cy6 - h4b / 2 - PAD), (cx8 - 1.4, cy8 + h5b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx7, cy7 - h4b / 2 - PAD), (cx8 + 1.4, cy8 + h5b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Bottom row: corroborating robustness checks ----
y6 = 0.3
h6b = 1.6
_, _, w9, h9, cx9, cy9 = box((0.2, y6), 7.1, h6b,
    "Model uncertainty does not track\nactual external error ($\\rho=-0.08$,\nnot significant)",
    DARKBLUE, fontsize=12.5)
_, _, w10, h10, cx10, cy10 = box((7.7, y6), 7.1, h6b,
    "Removing the most influential\ntraining points does not\nnarrow the collapse",
    DARKBLUE, fontsize=12.5)

arrow((cx8 - 1.4, cy8 - h5b / 2 - PAD), (cx9, cy9 + h6b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx8 + 1.4, cy8 - h5b / 2 - PAD), (cx10, cy10 + h6b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=300, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
