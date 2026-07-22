"""
Phase 2: Classifier-free Riemannian separability on Dataset 2a.
For each subject: per-class covariance means on the SPD manifold,
between-class vs within-class geodesic distances -> separability ratio.
Then correlate separability against Phase 1 CSP+LDA kappa.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# --- Publication-quality style (shared across all figures) ---
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

def save_pub(fig_basename):
    """Save a figure in 3 formats: PDF (vector), TIF (JEI), PNG (preview)."""
    plt.savefig(f"figures/{fig_basename}.pdf")
    plt.savefig(f"figures/{fig_basename}.tif", dpi=300)
    plt.savefig(f"figures/{fig_basename}.png", dpi=300)

import mne
from moabb.datasets import BNCI2014_001
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann

# --- Config: identical to Phase 1 ---
FMIN, FMAX = 8.0, 30.0
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
CLASSES = [1, 2, 3, 4]  # left_hand, right_hand, feet, tongue

dataset = BNCI2014_001()

def get_epochs_for_session(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, event_id=None, tmin=TMIN, tmax=TMAX,
                        baseline=None, preload=True, verbose=False)
    return epochs

def separability_ratio(covs, labels):
    """Between-class geodesic spread / within-class geodesic spread."""
    class_means = {}
    within = []
    for c in CLASSES:
        Cc = covs[labels == c]
        mc = mean_riemann(Cc)              # Riemannian (geometric) mean of the class
        class_means[c] = mc
        d = [distance_riemann(Cc[i], mc) for i in range(len(Cc))]
        within.append(np.mean(d))
    within_spread = np.mean(within)
    between = []
    for i in range(len(CLASSES)):
        for j in range(i + 1, len(CLASSES)):
            between.append(distance_riemann(class_means[CLASSES[i]],
                                            class_means[CLASSES[j]]))
    between_spread = np.mean(between)
    # epsilon guard (outside review item 6): if within_spread -> 0 the ratio
    # blows up to inf silently. Fail LOUDLY instead of papering over it with a
    # clamp (a clamp would return a misleading finite number). This is a no-op on
    # the current data: within_spread ranges 2.12-2.98 across all 9 subjects,
    # i.e. ~2e12x this threshold, so it never triggers and outputs are unchanged.
    _EPS = 1e-12
    if within_spread < _EPS:
        raise RuntimeError(
            f"within_spread={within_spread:.3e} < {_EPS}: within-class geodesic "
            "spread collapsed to ~0, so the separability ratio is undefined "
            "(class covariances are degenerate). This has never triggered on "
            "Dataset 2a; if it does, the covariances need inspection, not a "
            "finite ratio.")
    return between_spread / within_spread, between_spread, within_spread

rows = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    ep = get_epochs_for_session(data[sess[0]])     # TRAIN session
    X = ep.get_data(copy=False)
    y = ep.events[:, -1]

    covs = Covariances(estimator="oas").transform(X)  # shrinkage -> stable SPD
    ratio, between, within = separability_ratio(covs, y)
    rows.append(dict(subject=subj, sep_ratio=ratio,
                     between=between, within=within))
    print(f"Subject {subj}: separability={ratio:.3f}  "
          f"(between={between:.3f}, within={within:.3f})")

sep_df = pd.DataFrame(rows)

# --- Merge with Phase 1 kappa ---
k = pd.read_csv("results/phase1_results.csv")
k = k[k["subject"].notna()].copy()
k = k[k["subject"] <= 9].copy()
k = k.drop_duplicates(subset="subject")
k["subject"] = k["subject"].astype(int)
merged = sep_df.merge(k[["subject", "kappa", "accuracy"]], on="subject")
merged.to_csv("results/phase2_separability.csv", index=False)
print("\n", merged.round(3).to_string(index=False))

r = np.corrcoef(merged["sep_ratio"], merged["kappa"])[0, 1]
print(f"\nPearson r (separability vs kappa) = {r:.3f}")

# --- Key figure: separability vs classifier kappa (APA grayscale) ---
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

# APA formatting
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout()
save_pub("phase2_separability_vs_kappa")
