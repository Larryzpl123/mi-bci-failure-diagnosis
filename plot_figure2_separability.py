"""Figure 2 -- classifier-free separability index vs CSP+LDA kappa."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.stats import pearsonr
import _figstyle; _figstyle.apply()

p1 = pd.read_csv("results/phase1_results.csv").set_index("subject")
p2 = pd.read_csv("results/phase2_separability.csv").set_index("subject")
d = p2.copy()  # phase2 CSV already carries the phase1 kappa column
LOW = [2, 5, 6]
r, p = pearsonr(d["sep_ratio"], d["kappa"])

fig, ax = plt.subplots(figsize=(5.2, 4.4))
m = d.index.isin(LOW)
ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=42, facecolor="white",
           edgecolor="black", linewidth=1.0, zorder=3, label="Adequate performers")
ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=46, facecolor="0.25",
           edgecolor="black", linewidth=1.0, marker="s", zorder=3,
           label="Low performers (S2, S5, S6)")
b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
xs = np.linspace(d["sep_ratio"].min() - .04, d["sep_ratio"].max() + .04, 50)
ax.plot(xs, b * xs + a, color="black", linewidth=0.9, linestyle="--", zorder=2)
# the three low performers sit almost on top of each other -- offset by hand
OFF = {2: (10, -1), 5: (-3, 10), 6: (9, -10), 9: (-24, 2)}
for s in d.index:
    ax.annotate(f"S{s}", (d.loc[s, "sep_ratio"], d.loc[s, "kappa"]),
                textcoords="offset points", xytext=OFF.get(s, (6, -3)), fontsize=8)
ax.set_xlim(0.20, 0.98)
ax.set_ylim(0.225, 0.755)
ax.set_xlabel("Riemannian separability index (between / within)")
ax.set_ylabel("Cohen's κ  (CSP+LDA, session E)")
ax.text(.04, .95, f"r(7) = {r:.2f},  p = {p:.4f}".replace("0.", "."),
        transform=ax.transAxes, va="top", fontsize=9)
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
_figstyle.save(fig, "figure2_separability")
print(f"  r={r:.4f} p={p:.5f}")
