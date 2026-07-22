"""Figure 4 -- permutation null distributions of delta-kappa, per subject."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
import _figstyle; _figstyle.apply()

perm = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
fig, axes = plt.subplots(3, 3, figsize=(6.9, 5.4), sharex=True)
for ax, s in zip(axes.ravel(), sorted(perm.index)):
    null = np.load(f"permutation_nulls/perm_null_delta_S{s}.npy")
    obs, pv = perm.loc[s, "delta"], perm.loc[s, "p_delta"]
    ax.hist(null, bins=28, facecolor="0.80", edgecolor="black", linewidth=0.4, zorder=2)
    ax.axvline(obs, color="black", linewidth=1.4, zorder=3)
    ptxt = "p < .001" if pv <= 1 / (len(null) + 1) else f"p = {pv:.3f}".replace("0.", ".")
    ax.set_title(f"S{s}   {ptxt}", fontsize=8.5)
    ax.set_yticks([])
    ax.tick_params(labelsize=7.5)
    ax.spines["left"].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("Δκ under permuted labels", fontsize=8)
fig.text(0.005, 0.5, "Permutation count (1000 per subject)", rotation=90,
         va="center", fontsize=8.5)
plt.tight_layout(rect=[0.02, 0, 1, 1])
_figstyle.save(fig, "figure4_nulls")
