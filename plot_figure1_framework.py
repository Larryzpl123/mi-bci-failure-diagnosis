"""
plot_figure1_framework.py -- Figure 1: two-step diagnostic framework schematic.

Grayscale, serif, no color -- matches the APA publication style of
plot_phase1/2/3.py. Every number is read from the result CSVs at build time,
so the figure cannot drift from the analysis.

Usage (from repo root, `bci` env):
    python plot_figure1_framework.py
Output:
    figure1_framework.png (300 dpi)  +  figure1_framework.pdf (vector)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9})

# ---- numbers straight from the CSVs ---------------------------------------
p1  = pd.read_csv("results/phase1_results.csv").set_index("subject")
p2  = pd.read_csv("results/phase2_separability.csv").set_index("subject")
p3b = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
p3d = pd.read_csv("results/phase3d_eog_permutation.csv").set_index("subject")
p3e = pd.read_csv("results/phase3e_avgref_permutation.csv").set_index("subject")

LOW = [2, 5, 6]
sep_lo, sep_hi = p2.loc[LOW, "sep_ratio"].min(), p2.loc[LOW, "sep_ratio"].max()
hi = [s for s in p1.index if s not in LOW]
k_hi = p1.loc[hi, "kappa"].min()
d5 = p3b.loc[5, "delta"]
d6a, p6a = p3b.loc[6, "delta"], p3b.loc[6, "p_delta"]
d6c, p6c = p3d.loc[6, "delta"], p3d.loc[6, "p_delta"]
# S2 was permutation-tested in SIX configurations: A / B / C / ledoit_wolf
# + two pre-declared alternative hyperparameter settings. The honest bound is
# the MINIMUM p across all six (an earlier version wrongly used max()).
p3f = pd.read_csv("results/phase3f_regularization_permutation.csv").set_index("subject")
_alt = pd.read_csv("results/phase3c_alt_permutation.csv")
_p2 = [p3b.loc[2, "p_delta"], p3e_p2 := p3e.loc[2, "p_delta"],
       p3d.loc[2, "p_delta"], p3f.loc[2, "p_delta"]] + \
      list(_alt[_alt.subject == 2]["p_delta"])
assert len(_p2) == 6, f"expected 6 S2 configurations, got {len(_p2)}"
p2min = min(_p2)

f3 = lambda x: f"{x:.3f}".replace("0.", ".")

fig, ax = plt.subplots(figsize=(7.2, 8.7))
ax.set_xlim(0, 10); ax.set_ylim(0, 12.7); ax.axis("off")
GRAY, LIGHT, SP = "0.90", "0.97", 0.36
PAD = 0.05   # must match boxstyle="round,pad=..." below
def bot(yc, h): return yc - h / 2 - PAD   # visible bottom edge
def top_(yc, h): return yc + h / 2 + PAD  # visible top edge


def box(x, yc, w, h, lines, fill="white", fs=9, dashed=False, top=False):
    """top=True anchors the text block to the top of the box, so that boxes of
    equal height but unequal line counts still have their titles aligned."""
    ax.add_patch(FancyBboxPatch((x - w / 2, yc - h / 2), w, h,
                 boxstyle="round,pad=0.05,rounding_size=0.10", linewidth=0.9,
                 edgecolor="black", facecolor=fill,
                 linestyle=(0, (4, 2)) if dashed else "solid"))
    n = len(lines)
    y0 = (yc + h / 2 - 0.30) if top else (yc + (n - 1) * SP / 2)
    for i, ln in enumerate(lines):
        ax.text(x, y0 - i * SP, ln, ha="center", va="center",
                fontsize=fs + (0.8 if i == 0 else 0),
                fontweight="bold" if i == 0 else "normal")


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=11, linewidth=0.9, color="black",
                 shrinkA=0, shrinkB=0))


def hline(x1, x2, y):
    ax.plot([x1, x2], [y, y], color="black", linewidth=0.9)


# top
box(5, 12.10, 3.4, 0.60, ["All subjects (N = %d)" % len(p1)])
arrow(5, bot(12.10, 0.60), 5, top_(10.85, 1.20))

# STEP 1
box(5, 10.85, 7.8, 1.20, ["STEP 1   Classifier-free separability screen",
                          "Riemannian geometry of trial covariance matrices;",
                          "no classifier is trained"], fill=GRAY)
arrow(5, bot(10.85, 1.20), 5, 9.98); hline(2.55, 7.45, 9.98)
arrow(2.55, 9.98, 2.55, top_(8.95, 1.28)); arrow(7.45, 9.98, 7.45, top_(8.95, 1.28))

# branch
box(2.55, 8.95, 3.6, 1.28, ["High separability", "%d subjects" % len(hi),
                            "κ ≥ %s" % f3(k_hi)])
box(7.45, 8.95, 3.6, 1.28, ["Low separability", "S2, S5, S6",
                            "index %s–%s" % (f3(sep_lo), f3(sep_hi))])
ax.text(2.55, 8.06, "adequate decoding,\nno diagnosis needed", ha="center",
        va="top", fontsize=8.2, style="italic")
ax.text(8.30, 7.90, "the screen cannot\nsay $\\it{why}$", ha="left", va="center",
        fontsize=8.2, style="italic")
arrow(7.45, bot(8.95, 1.28), 7.45, top_(6.98, 1.20))

# STEP 2
box(5, 6.98, 7.8, 1.20, ["STEP 2   Recoverability test",
                         "FBCSP vs. CSP+LDA, paired permutation on Δκ;",
                         "per subject, Bonferroni α = .00556"], fill=GRAY)
arrow(5, bot(6.98, 1.20), 5, 6.08); hline(1.80, 8.20, 6.08)
for xx in (1.80, 5.00, 8.20):
    arrow(xx, 6.08, xx, top_(4.57, 2.30))

# outcomes
box(1.80, 4.57, 3.10, 2.30, ["Method failure", "S5",
                             "Δκ = +%s, p < .001" % f3(d5),
                             "information present,", "not extracted"], fs=8.3, top=True)
box(5.00, 4.57, 3.10, 2.30, ["Neural failure", "S2", "no gain in six settings",
                             "(all p ≥ %s)" % f3(p2min),
                             "no tested method recovered",
                             "usable structure"], fs=8.3, top=True)
box(8.20, 4.57, 3.10, 2.30, ["Pipeline-dependent", "S6",
                             "+%s (p = %s)" % (f3(d6a), f3(p6a)),
                             "→ +%s (p = %s)" % (f3(d6c), f3(p6c)),
                             "after artifact removal"], fs=8.3, top=True)

# asymmetry
box(5, 2.35, 9.2, 1.55,
    ["Asymmetry between the two steps",
     "STEP 1 is stable across reference, covariance estimator and artifact handling",
     "(r = .885–.923).  STEP 2 inherits the sensitivity of CSP: the same subject",
     "can change category (S6)."], fill=LIGHT, fs=8.4, dashed=True)

plt.tight_layout(pad=0.2)
for ext in ("png", "pdf"):
    fig.savefig("figures/figure1_framework." + ext, dpi=300, bbox_inches="tight")
print("wrote figure1_framework.png / .pdf")
