"""Plot-only script for Phase 3. Reads phase3_comparison.csv, no computation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
    "font.family": "sans-serif", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

def save_pub(name):
    plt.savefig(f"figures/{name}.pdf"); plt.savefig(f"figures/{name}.tif", dpi=300); plt.savefig(f"figures/{name}.png", dpi=300)

# Read precomputed results — no recomputation
tbl = pd.read_csv("results/phase3_comparison.csv")

x = np.arange(len(tbl)); w = 0.27
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w, tbl["kappa_csp"],   w, label="CSP+LDA",
       color="#404040", edgecolor="black", linewidth=0.6)
ax.bar(x,     tbl["kappa_fbcsp"], w, label="FBCSP+LDA",
       color="#A0A0A0", edgecolor="black", linewidth=0.6, hatch="//")
ax.bar(x + w, tbl["kappa_mdm"],   w, label="MDM",
       color="white", edgecolor="black", linewidth=0.6, hatch="..")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([f"S{s}" for s in tbl["subject"]])
ax.set_ylabel("Cohen's \u03ba")
ax.set_xlabel("Subject")
ax.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black"); ax.spines["bottom"].set_color("black")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3,
          frameon=True, edgecolor="black", fancybox=False)
plt.tight_layout()
save_pub("phase3_method_comparison")
print("Done — replotted from phase3_comparison.csv (no recompute).")
