# -*- coding: utf-8 -*-
"""Build the two conceptual figures for the pet-app review decision paper."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.6,
})

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)

INK = "#1a1a1a"
BLUE = "#2f5597"
BLUE_L = "#dce6f2"
GREY = "#6f6f6f"
GREY_L = "#efefef"
ACC = "#b45309"
ACC_L = "#fbe8d3"


def box(ax, x, y, w, h, title, lines, fc, ec, title_size=7.8, body_size=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                                linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK, zorder=3)
    ty = y + h - 0.095
    for ln in lines:
        ax.text(x + 0.012, ty, ln, ha="left", va="top", fontsize=body_size,
                color=INK, zorder=3)
        ty -= 0.045


def arrow(ax, p1, p2, style="-|>", ls="-", color=INK, lw=0.9):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=8,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=1.0, shrinkB=1.0, zorder=1))


# ------------------------------------------------------------------ Figure 1
fig, ax = plt.subplots(figsize=(7.0, 3.1), dpi=300)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

y0, h, w = 0.50, 0.40, 0.172
xs = [0.012, 0.202, 0.392, 0.582, 0.772]
titles = ["1 Collection", "2 Preprocessing", "3 Extraction", "4 Ranking", "5 Decision"]
bodies = [
    ["store feeds", "CN + US storefronts", "46 pet-care apps", "text, rating, version"],
    ["privacy masking", "script tagging", "duplicate groups", "version mapping"],
    ["8 dimensions", "severity band", "evidence span", "abstention"],
    ["signals + metadata", "entropy + AHP", "TOPSIS closeness", "capacity top-B"],
    ["retrieved rules", "conflict routing", "developer brief", "owner checklist"],
]
for x, t, b in zip(xs, titles, bodies):
    warm = x in (0.392, 0.772)
    box(ax, x, y0, w, h, t, b, ACC_L if warm else BLUE_L, ACC if warm else BLUE)
for i in range(4):
    arrow(ax, (xs[i] + w + 0.002, y0 + h / 2), (xs[i + 1] - 0.002, y0 + h / 2))

# validation band
ax.add_patch(FancyBboxPatch((0.012, 0.12), 0.932, 0.245,
                            boxstyle="round,pad=0.004,rounding_size=0.010",
                            linewidth=0.8, edgecolor=GREY, facecolor=GREY_L, zorder=2))
ax.text(0.026, 0.315, "Validation status: corpus-wide audit completed (parse rate, verbatim spans, coverage)",
        ha="left", va="center", fontsize=6.4, color=INK, zorder=3)
ax.text(0.026, 0.245, "400-text rating-blind repeat  |  group-aware and temporal splits",
        ha="left", va="center", fontsize=6.4, color=INK, zorder=3)
ax.text(0.026, 0.175, "human gold standard: 400 reviews, two annotators (presence κ 0.65), 236 cells adjudicated",
        ha="left", va="center", fontsize=6.4, color=INK, zorder=3)
ax.text(0.026, 0.140, "rating-blind extractor against the adjudicated standard: pooled κ 0.61, macro F1 0.59",
        ha="left", va="center", fontsize=6.4, color=INK, zorder=3)

# feedback loop from extraction back to the band
arrow(ax, (0.478, y0 - 0.004), (0.478, 0.369), style="-|>", ls=(0, (3, 2)), color=GREY)
ax.text(0.030, 0.405, "contested cases return to the taxonomy and the prompt",
        fontsize=6.3, color=GREY, ha="left", va="center", style="italic")

fig.savefig(os.path.join(OUT, "fig1_pipeline.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2
fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

box(ax, 0.012, 0.52, 0.215, 0.38, "Evidence layer",
    ["review texts", "evidence spans", "store metadata", "release history"],
    GREY_L, GREY)
box(ax, 0.272, 0.52, 0.215, 0.38, "Index layer",
    ["dimension signals", "entropy and AHP", "combined weights", "TOPSIS closeness"],
    BLUE_L, BLUE)

frames = [
    (0.72, "Owner frame", "compare apps in a segment; state what fails"),
    (0.44, "Developer frame", "rank app-dimension cells; allocate B per quarter"),
    (0.16, "Platform frame", "rank apps for audit; route evidence to review"),
]
for y, t, s in frames:
    ax.add_patch(FancyBboxPatch((0.60, y), 0.385, 0.19, boxstyle="round,pad=0.004,rounding_size=0.010",
                                linewidth=0.9, edgecolor=BLUE, facecolor="white", zorder=2))
    ax.text(0.614, y + 0.135, t, fontsize=7.8, fontweight="bold", color=INK, zorder=3)
    ax.text(0.614, y + 0.070, s, fontsize=6.2, color=INK, zorder=3)

arrow(ax, (0.229, 0.71), (0.268, 0.71))
arrow(ax, (0.489, 0.71), (0.596, 0.815))
arrow(ax, (0.489, 0.71), (0.596, 0.535))
arrow(ax, (0.489, 0.60), (0.596, 0.255))

# constraint band
ax.add_patch(FancyBboxPatch((0.012, 0.02), 0.976, 0.105, boxstyle="round,pad=0.004,rounding_size=0.010",
                            linewidth=0.8, edgecolor=ACC, facecolor=ACC_L, zorder=2))
ax.text(0.026, 0.072, "Constraint layer: veterinary guidance  |  platform policy  |  privacy and deletion  |  device-safety rules",
        fontsize=6.2, color=INK, ha="left", va="center", zorder=3)
arrow(ax, (0.380, 0.127), (0.380, 0.516), style="-|>", ls=(0, (3, 2)), color=ACC)
arrow(ax, (0.700, 0.127), (0.700, 0.156), style="-|>", ls=(0, (3, 2)), color=ACC)
ax.text(0.388, 0.335, "retrieved passages\nand hard rules", fontsize=6.1, color=ACC,
        ha="left", va="center")

fig.savefig(os.path.join(OUT, "fig2_frames.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("figures written to", OUT)
