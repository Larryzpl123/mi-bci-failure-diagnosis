"""
Phase 3: Do stronger methods rescue the failing subjects (S2/S5/S6)?
Compares CSP+LDA (Phase 1) vs FBCSP+LDA vs Riemannian MDM, within-subject,
train on session T, test on session E. Adds per-subject permutation tests.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import cohen_kappa_score, accuracy_score, make_scorer
from sklearn.model_selection import permutation_test_score, StratifiedKFold
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM

# --- Config ---
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
CLASSES = [1, 2, 3, 4]
# Filter bank: overlapping 4-Hz sub-bands across mu+beta (the FBCSP standard)
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
N_CSP = 4          # CSP components per band (2 pairs); fewer per band since many bands
K_BEST = 8         # how many features to keep after mutual-info selection
N_PERM = 1000      # permutations for the significance test
kappa_scorer = make_scorer(cohen_kappa_score)

dataset = BNCI2014_001()

def load_raw_session(raws_dict):
    """Concatenate runs into ONE unfiltered Raw (we filter per-band later)."""
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    return raw

def epoch_band(raw, fmin, fmax):
    """Bandpass a copy of raw to [fmin,fmax] and epoch it. Returns X, y."""
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]

def fbcsp_features(raw, csp_list=None, fit=False):
    """
    Build FBCSP feature matrix: run CSP in each band, stack log-var features.
    If fit=True, fit a fresh CSP per band and return (features, fitted_csp_list, y).
    If fit=False, apply the provided csp_list (already fitted on train).
    """
    feats, y_ref = [], None
    new_csp = []
    for bi, (lo, hi) in enumerate(BANDS):
        X, y = epoch_band(raw, lo, hi)
        if y_ref is None:
            y_ref = y
        if fit:
            csp = CSP(n_components=N_CSP, reg=None, log=True)
            csp.fit(X, y)
            new_csp.append(csp)
            feats.append(csp.transform(X))
        else:
            feats.append(csp_list[bi].transform(X))
    F = np.concatenate(feats, axis=1)   # (n_trials, N_CSP * n_bands)
    if fit:
        return F, new_csp, y_ref
    return F, y_ref

rows = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr = load_raw_session(data[sess[0]])   # train session T
    raw_te = load_raw_session(data[sess[1]])   # eval session E

    # ---------- FBCSP + LDA ----------
    Ftr, csp_list, ytr = fbcsp_features(raw_tr, fit=True)
    Fte, yte = fbcsp_features(raw_te, csp_list=csp_list, fit=False)
    selector = SelectKBest(mutual_info_classif, k=min(K_BEST, Ftr.shape[1]))
    Ftr_s = selector.fit_transform(Ftr, ytr)
    Fte_s = selector.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    pred_fb = lda.predict(Fte_s)
    kappa_fb = cohen_kappa_score(yte, pred_fb)
    acc_fb = accuracy_score(yte, pred_fb)

    # ---------- Riemannian MDM ----------
    Xtr_b, ytr_b = epoch_band(raw_tr, 8, 30)
    Xte_b, yte_b = epoch_band(raw_te, 8, 30)
    Ctr = Covariances(estimator="oas").transform(Xtr_b)
    Cte = Covariances(estimator="oas").transform(Xte_b)
    mdm = MDM().fit(Ctr, ytr_b)
    pred_mdm = mdm.predict(Cte)
    kappa_mdm = cohen_kappa_score(yte_b, pred_mdm)
    acc_mdm = accuracy_score(yte_b, pred_mdm)

    # ---------- Permutation test (within-session structure check) ----------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    _, _, pval_mdm = permutation_test_score(
        MDM(), Ctr, ytr_b, scoring=kappa_scorer, cv=cv,
        n_permutations=N_PERM, random_state=0, n_jobs=-1)

    rows.append(dict(subject=subj,
                     kappa_fbcsp=kappa_fb, acc_fbcsp=acc_fb,
                     kappa_mdm=kappa_mdm, acc_mdm=acc_mdm,
                     mdm_perm_p=pval_mdm))
    print(f"S{subj}: FBCSP k={kappa_fb:.3f} | MDM k={kappa_mdm:.3f} "
          f"| MDM perm p={pval_mdm:.3f}")

phase3 = pd.DataFrame(rows)

# --- Merge with Phase 1 (CSP+LDA) for the three-way table ---
p1 = pd.read_csv("results/phase1_results.csv")
p1 = p1[p1["subject"].notna() & (p1["subject"] <= 9)].copy()
p1 = p1.drop_duplicates(subset="subject", keep="first")
p1["subject"] = p1["subject"].astype(int)
p1 = p1.rename(columns={"kappa": "kappa_csp", "accuracy": "acc_csp"})

tbl = p1[["subject", "kappa_csp"]].merge(phase3, on="subject")
tbl = tbl[["subject", "kappa_csp", "kappa_fbcsp", "kappa_mdm", "mdm_perm_p"]]
tbl.to_csv("results/phase3_comparison.csv", index=False)
print("\n=== Three-way kappa comparison ===")
print(tbl.round(3).to_string(index=False))

# --- Grouped bar chart (APA: grayscale + hatch, black-and-white friendly) ---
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
labels = [f"S{s}" for s in tbl["subject"]]
ax.set_xticklabels(labels)
# Bold the failing subjects' x labels (APA grayscale: weight, not color)
for tick, s in zip(ax.get_xticklabels(), tbl["subject"]):
    if int(s) in (2, 5, 6):
        tick.set_fontweight("bold")
ax.set_ylabel("Cohen's \u03ba")
ax.set_xlabel("Subject (bold = failing)")

# APA formatting
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3,
          frameon=True, edgecolor="black", fancybox=False)

plt.tight_layout()
save_pub("phase3_method_comparison")
