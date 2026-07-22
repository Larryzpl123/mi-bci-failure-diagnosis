"""Plot-only script for Phase 1. Reads phase1_results.csv, no computation."""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
APA_GRAY = "#808080"
APA_BLACK = "#000000"

def save_pub(name):
    plt.savefig(f"figures/{name}.pdf"); plt.savefig(f"figures/{name}.tif", dpi=300); plt.savefig(f"figures/{name}.png", dpi=300)

# Read precomputed results — no recomputation
df = pd.read_csv("results/phase1_results.csv")
df = df[df["subject"].notna() & (df["subject"] <= 9)].drop_duplicates(subset="subject")
df["subject"] = df["subject"].astype(int)

fig, ax = plt.subplots(figsize=(7, 4.5))
subjects = df["subject"]
bar_colors = [APA_BLACK if s in (2, 5, 6) else APA_GRAY for s in subjects]
ax.bar(subjects.astype(str), df["kappa"], color=bar_colors,
       edgecolor="black", linewidth=0.6)

ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Cohen's \u03ba")
ax.set_xlabel("Subject")
ax.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black"); ax.spines["bottom"].set_color("black")

ax.legend(handles=[Patch(facecolor=APA_GRAY, edgecolor="black", label="Standard"),
                   Patch(facecolor=APA_BLACK, edgecolor="black", label="Failing (S2, S5, S6)")],
          loc="lower right", bbox_to_anchor=(1.0, 1.02),
          ncol=2, frameon=True, edgecolor="black", fancybox=False)

plt.tight_layout()
save_pub("phase1_kappa_by_subject")
print("Done — replotted Phase 1 from phase1_results.csv (no recompute).")
