"""Plot-only script for Phase 2. Reads phase2_separability.csv, no heavy computation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black", "axes.titlecolor": "black",
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

def save_pub(name):
    plt.savefig(f"figures/{name}.pdf"); plt.savefig(f"figures/{name}.tif", dpi=300); plt.savefig(f"figures/{name}.png", dpi=300)

# Read precomputed results — no recomputation
merged = pd.read_csv("results/phase2_separability.csv")
merged["subject"] = merged["subject"].astype(int)
from scipy.stats import pearsonr
r, p = pearsonr(merged["sep_ratio"], merged["kappa"])
print(f"Pearson r = {r:.3f}, p = {p:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(merged["sep_ratio"], merged["kappa"], s=70, zorder=3,
           color="black", edgecolors="black", linewidths=0.8)

# Gray dashed ellipse around the failing cluster (S2/S5/S6)
cluster_ids = [2, 5, 6]
cl = merged[merged["subject"].isin(cluster_ids)]
cx, cy = cl["sep_ratio"].mean(), cl["kappa"].mean()
ell = Ellipse((cx, cy),
              width=(cl["sep_ratio"].max() - cl["sep_ratio"].min()) + 0.07,
              height=(cl["kappa"].max() - cl["kappa"].min()) + 0.06,
              facecolor="#D0D0D0", alpha=0.5, edgecolor="black",
              lw=1.0, linestyle="--", zorder=1)
ax.add_patch(ell)
ax.annotate("S2, S5, S6\n(failing subjects)",
            xy=(cx, cy), xytext=(cx + 0.16, cy + 0.04),
            textcoords="data", fontsize=10, color="black",
            ha="left", va="bottom",
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0,
                            shrinkA=0, shrinkB=8))

# Label the other six individually
other_offsets = {1: (8, 4), 3: (8, -12), 4: (10, 6),
                 7: (8, 6), 8: (-22, 6), 9: (8, 6)}
for _, row in merged.iterrows():
    s = int(row["subject"])
    if s in cluster_ids:
        continue
    dx, dy = other_offsets[s]
    ax.annotate(f"S{s}", xy=(row["sep_ratio"], row["kappa"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=11, zorder=5,
                arrowprops=dict(arrowstyle="-", color="#808080", lw=0.5, alpha=0.7))

xpad = (merged["sep_ratio"].max() - merged["sep_ratio"].min()) * 0.18
ypad = (merged["kappa"].max() - merged["kappa"].min()) * 0.18
ax.set_xlim(merged["sep_ratio"].min() - xpad, merged["sep_ratio"].max() + xpad)
ax.set_ylim(merged["kappa"].min() - ypad, merged["kappa"].max() + ypad)
ax.set_xlabel("Riemannian separability ratio (classifier-free)")
ax.set_ylabel("CSP+LDA \u03ba")
ax.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black"); ax.spines["bottom"].set_color("black")

plt.tight_layout()
save_pub("phase2_separability_vs_kappa")
print("Done — replotted Phase 2 from phase2_separability.csv (no recompute).")
