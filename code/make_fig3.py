# -*- coding: utf-8 -*-
"""Figure 3: segment signature, each dimension relative to its corpus rate."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.6,
})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

res = json.load(open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8"))
pbs = res["prevalence_by_segment"]
overall = res["prevalence"]

DIMS = ["D%d" % i for i in range(1, 9)]
LABELS = ["D1 reliability", "D2 health information", "D3 service fulfilment",
          "D4 commerce and payment", "D5 device connectivity", "D6 data and privacy",
          "D7 community governance", "D8 usability and value"]
SEGS = [("health", "Health"), ("community", "Community"), ("commerce", "Commerce"),
        ("services", "Services"), ("devices", "Devices")]
KEY = {"services": "service", "devices": "device"}

M = np.zeros((len(DIMS), len(SEGS)))
for j, (seg, _) in enumerate(SEGS):
    key = KEY.get(seg, seg)
    for i, d in enumerate(DIMS):
        M[i, j] = pbs[key][d] / overall[d]["share"]

L = np.log2(M)

fig, ax = plt.subplots(figsize=(6.7, 3.2), dpi=300)
vmax = 3.0
im = ax.imshow(np.clip(L, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

ax.set_xticks(range(len(SEGS)))
ax.set_xticklabels([s[1] for s in SEGS])
ax.set_yticks(range(len(DIMS)))
ax.set_yticklabels(LABELS)
ax.set_xlabel("Segment", labelpad=3)
ax.tick_params(length=0)

for i in range(len(DIMS)):
    for j in range(len(SEGS)):
        r = M[i, j]
        txt = ("%.1f×" % r) if r >= 1 else ("%.2f×" % r if r >= 0.1 else "<0.1×")
        col = "white" if abs(L[i, j]) > 1.35 else "#1a1a1a"
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=col)

for x in np.arange(-0.5, len(SEGS), 1):
    ax.axvline(x, color="white", lw=1.6)
for y in np.arange(-0.5, len(DIMS), 1):
    ax.axhline(y, color="white", lw=1.6)

cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.030)
cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
cb.set_ticklabels(["0.13×", "0.25×", "0.5×", "1×", "2×", "4×", "8×"])
cb.ax.tick_params(labelsize=6.2, length=2)
cb.set_label("Prevalence relative to the corpus rate", fontsize=6.6, labelpad=4)
cb.outline.set_linewidth(0.4)

fig.tight_layout()
out = os.path.join(OUT, "fig3_segment_signature.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out, os.path.getsize(out))
