"""
Phase 3g: is the neural-failure diagnosis just session nonstationarity?

WHY
---
phase3_stronger_methods.py runs a within-session permutation test on session T
(5-fold CV, MDM) and finds p < .001 for every subject, including S2. But it
discards the score itself:

    _, _, pval_mdm = permutation_test_score(...)   # first return value dropped

Knowing only that structure is present in T leaves an obvious question open: if a
subject decodes inside session T but not from T to E, that would be a failure to
TRANSFER across recording days, not an absence of information, and the framework
would be measuring the wrong thing. This script recovers the discarded score and
makes the comparison explicit:

    within-session (5-fold CV on T)   vs   cross-session (train T, test E)

WHAT IT FOUND
-------------
No transfer deficit. S2's within-to-cross-session drop (+.073) ranks fourth of
the nine subjects, and three well-decoded subjects (S3, S7, S9) drop further. S2
is weak in both settings (.346 within, .273 across) rather than strong within and
weak across. The decline from within- to cross-session evaluation is a property
of the dataset as a whole, T and E being recorded on different days, and is not
specific to the subjects the framework calls neural failures.

Preprocessing is variant A, identical to phase1_baseline.py and
phase3_stronger_methods.py: 8-30 Hz FIR (firwin), 0.5-2.5 s after cue, mastoid
reference, no EOG removal, all 288 trials kept.

CAVEAT
------
The two columns are not directly comparable. 5-fold CV trains on about 230 trials
and tests on the same recording day; T to E trains on all 288 and tests on a
different day. Part of every gap is training-set size, not nonstationarity. S5
makes this concrete with a NEGATIVE gap: its within-session kappa (.171) is the
lowest in the cohort while its cross-session kappa is .282. Treat these as
directional evidence, not as effect sizes.

Usage (from repo root):
    python phase3g_within_session.py
Output:
    results/phase3g_within_session.csv
"""
import numpy as np
import pandas as pd

import mne
from moabb.datasets import BNCI2014_001
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.model_selection import (cross_val_score, permutation_test_score,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM

# --- Config: mirrors phase1_baseline.py / phase3_stronger_methods.py ---------
TMIN, TMAX = 0.5, 2.5
FMIN, FMAX = 8, 30
N_CSP = 6            # phase1: 3 pairs -> 6 log-var features
N_SPLITS = 5
N_PERM = 1000
SUBJECTS = list(range(1, 10))
VERIFY_SUBJ = 2      # recompute this subject's MDM permutation p as a self-check

kappa_scorer = make_scorer(cohen_kappa_score)
dataset = BNCI2014_001()


def load_raw_session(raws_dict):
    """Concatenate the runs of one session into a single EEG-only Raw."""
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    return raw


def epoch_band(raw, fmin, fmax):
    """Bandpass a copy of raw and epoch it. Returns X, y."""
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


rows = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr = load_raw_session(data[sess[0]])          # session T only

    X, y = epoch_band(raw_tr, FMIN, FMAX)
    C = Covariances(estimator="oas").transform(X)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)

    # ---- within-session CV, CSP+LDA (CSP refit inside every fold) ----------
    pipe = Pipeline([("csp", CSP(n_components=N_CSP, reg=None, log=True)),
                     ("lda", LinearDiscriminantAnalysis())])
    s_csp = cross_val_score(pipe, X, y, scoring=kappa_scorer, cv=cv, n_jobs=-1)

    # ---- within-session CV, MDM (same estimator as the phase3 perm test) ---
    s_mdm = cross_val_score(MDM(), C, y, scoring=kappa_scorer, cv=cv, n_jobs=-1)

    perm_p = np.nan
    if subj == VERIFY_SUBJ:
        _, _, perm_p = permutation_test_score(
            MDM(), C, y, scoring=kappa_scorer, cv=cv,
            n_permutations=N_PERM, random_state=0, n_jobs=-1)

    rows.append(dict(subject=subj,
                     cv_kappa_csp=s_csp.mean(), cv_kappa_csp_sd=s_csp.std(),
                     cv_kappa_mdm=s_mdm.mean(), cv_kappa_mdm_sd=s_mdm.std(),
                     recomputed_mdm_perm_p=perm_p,
                     n_trials_T=len(y)))
    print(f"S{subj}: within-T CV  CSP+LDA k={s_csp.mean():.4f} "
          f"(sd {s_csp.std():.3f}) | MDM k={s_mdm.mean():.4f}")

out = pd.DataFrame(rows).set_index("subject")

# ---- join the cross-session numbers already on disk ------------------------
p1 = pd.read_csv("results/phase1_results.csv").set_index("subject")
p3 = pd.read_csv("results/phase3_comparison.csv").set_index("subject")
out["cross_kappa_csp"] = p1["kappa"]
out["cross_kappa_mdm"] = p3["kappa_mdm"]
out["gap_csp"] = out["cv_kappa_csp"] - out["cross_kappa_csp"]
out["gap_mdm"] = out["cv_kappa_mdm"] - out["cross_kappa_mdm"]

# ---- SELF-CHECK: does this script's CV mirror phase3's permutation test? ---
ref = p3.loc[VERIFY_SUBJ, "mdm_perm_p"]
got = out.loc[VERIFY_SUBJ, "recomputed_mdm_perm_p"]
ok = abs(ref - got) < 1e-9
print(f"\n[SELF-CHECK] S{VERIFY_SUBJ} MDM permutation p: "
      f"phase3={ref:.6f}  recomputed={got:.6f}  -> {'PASS' if ok else 'FAIL'}")
if not ok:
    raise SystemExit("SELF-CHECK FAILED: preprocessing/CV does not mirror phase3. "
                     "Do not use these numbers.")

out.to_csv("results/phase3g_within_session.csv")

cols = ["cv_kappa_csp", "cross_kappa_csp", "gap_csp",
        "cv_kappa_mdm", "cross_kappa_mdm", "gap_mdm"]
print("\n=== Within-session (5-fold CV on T) vs cross-session (T -> E) ===")
print(out[cols].round(4).to_string())

print("\n=== The subjects the paper calls low performers ===")
for s in (2, 5, 6):
    r = out.loc[s]
    print(f"  S{s}: CSP+LDA within-T {r.cv_kappa_csp:.3f} -> cross-session "
          f"{r.cross_kappa_csp:.3f}   (gap {r.gap_csp:+.3f})")

r2 = out.loc[2]
print(f"\nS2 read-out: within-session CV kappa = {r2.cv_kappa_csp:.4f}, "
      f"cross-session kappa = {r2.cross_kappa_csp:.4f}, "
      f"gap = {r2.gap_csp:+.4f}")
print("If the within-session value is clearly above zero while the "
      "cross-session value is not, then what was measured is failure to "
      "TRANSFER, not absence of information -- and the paper's definition of "
      "'neural failure' has to be narrowed accordingly.")
print("\nwrote phase3g_within_session.csv")
