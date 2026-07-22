"""Figure 3 -- per-subject kappa for CSP+LDA, FBCSP and MDM (replaces old Table 3)."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
import _figstyle; _figstyle.apply()

d = pd.read_csv("results/phase3_comparison.csv").set_index("subject").sort_index()
cols = [("kappa_csp", "CSP+LDA", "white"),
        ("kappa_fbcsp", "FBCSP", "0.55"),
        ("kappa_mdm", "MDM", "0.20")]
x = np.arange(len(d)); w = 0.26

fig, ax = plt.subplots(figsize=(6.6, 3.7))
for i, (c, lab, fc) in enumerate(cols):
    ax.bar(x + (i - 1) * w, d[c], w, label=lab, facecolor=fc,
           edgecolor="black", linewidth=0.8, zorder=3)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"S{s}" for s in d.index])
# the three lowest baseline performers get bold tick labels (see caption)
LOW = {2, 5, 6}
for lab, s_ in zip(ax.get_xticklabels(), d.index):
    if s_ in LOW:
        lab.set_fontweight("bold")
ax.set_ylabel("Cohen's κ  (session E)")
ax.set_ylim(0, max(d[[c for c, _, _ in cols]].max()) * 1.22)
ax.legend(loc="upper right", ncol=3, fontsize=8)
plt.tight_layout()
_figstyle.save(fig, "figure3_methods")
