"""Shared publication style for figure1-4 (APA grayscale, serif, no grid)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9,
        "axes.linewidth": 0.8, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": True, "legend.edgecolor": "black",
        "legend.fancybox": False, "legend.framealpha": 1.0,
    })

def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {stem}.png / .pdf")
