"""
Phase 1: Within-subject CSP+LDA baseline on BCI Competition IV Dataset 2a.
Train on session T, test on session E. Reports per-subject accuracy + kappa.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
# APA grayscale palette
APA_GRAY = "#808080"
APA_BLACK = "#000000"

def save_pub(fig_basename):
    """Save a figure in 3 formats: PDF (vector), TIF (JEI), PNG (preview)."""
    plt.savefig(f"figures/{fig_basename}.pdf")
    plt.savefig(f"figures/{fig_basename}.tif", dpi=300)
    plt.savefig(f"figures/{fig_basename}.png", dpi=300)

from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001  # this IS Dataset 2a

# --- Config ---
FMIN, FMAX = 8.0, 30.0      # mu + beta, the motor-imagery band
TMIN, TMN_NOTE = 0.5, None  # seconds after cue onset
TMAX = 2.5                  # 2 s window inside the 4 s imagery period
N_CSP = 6                   # CSP components (3 pairs); standard for 4-class
SUBJECTS = list(range(1, 10))

dataset = BNCI2014_001()
EVENT_ID = dict(left_hand=1, right_hand=2, feet=3, tongue=4)

def get_epochs_for_session(raws_dict, sfreq_band=(FMIN, FMAX)):
    """Concatenate runs in a session into epochs (X) and labels (y)."""
    import mne
    raws = []
    for run_key in sorted(raws_dict.keys()):
        raws.append(raws_dict[run_key])
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")                      # drop EOG channels
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, event_id=None, tmin=TMIN, tmax=TMAX,
                        baseline=None, preload=True, verbose=False)
    return epochs

results = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess_names = sorted(data.keys())
    train_epochs = get_epochs_for_session(data[sess_names[0]])
    test_epochs  = get_epochs_for_session(data[sess_names[1]])

    Xtr = train_epochs.get_data(copy=False)
    ytr = train_epochs.events[:, -1]
    Xte = test_epochs.get_data(copy=False)
    yte = test_epochs.events[:, -1]

    clf = Pipeline([
        ("csp", CSP(n_components=N_CSP, reg=None, log=True)),
        ("lda", LinearDiscriminantAnalysis()),
    ])
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    kappa = cohen_kappa_score(yte, pred)
    results.append(dict(subject=subj, accuracy=acc, kappa=kappa,
                        n_train=len(ytr), n_test=len(yte)))
    print(f"Subject {subj}: acc={acc:.3f}  kappa={kappa:.3f}  "
          f"(train n={len(ytr)}, test n={len(yte)})")

df = pd.DataFrame(results)
df.to_csv("results/phase1_results.csv", index=False)   # 9 真实受试者, 不含 mean

df_display = df.copy()
df_display.loc["mean"] = df_display.mean(numeric_only=True)
print("\n", df_display.round(3).to_string())

# --- Bar chart: per-subject kappa (APA grayscale) ---
plot_df = df[df["subject"].notna()]
fig, ax = plt.subplots(figsize=(7, 4.5))
subjects = plot_df["subject"].astype(int)

# APA: failing subjects black, others gray
bar_colors = [APA_BLACK if s in (2, 5, 6) else APA_GRAY for s in subjects]
ax.bar(subjects.astype(str), plot_df["kappa"], color=bar_colors,
       edgecolor="black", linewidth=0.6)

ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Cohen's \u03ba")
ax.set_xlabel("Subject")

# APA formatting: no gridlines, no top/right spines
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# Legend: top-right, boxed
ax.legend(handles=[Patch(facecolor=APA_GRAY, edgecolor="black", label="Standard"),
                   Patch(facecolor=APA_BLACK, edgecolor="black", label="Failing (S2, S5, S6)")],
          loc="lower right", bbox_to_anchor=(1.0, 1.02),
          ncol=2, frameon=True, edgecolor="black", fancybox=False)

plt.tight_layout()
save_pub("phase1_kappa_by_subject")
