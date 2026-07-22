"""
probe_eog_reference.py — decide the phase3d design by measurement, not by guessing.

THE PROBLEM
-----------
mne.preprocessing.EOGRegression refuses to run until an average EEG reference
has been set:

    RuntimeError: No average reference for the EEG channels has been set.
                  Use inst.set_eeg_reference(projection=True) to do so.

It is right to refuse: regression weights are only meaningful relative to a known
reference. But Dataset 2a is recorded with the LEFT MASTOID as reference
(description.pdf), and phase1/2/3/3b all ran on that reference untouched.

So "just add set_eeg_reference" would change TWO things at once:
    (1) the reference (mastoid -> average)
    (2) the EOG correction
and phase3d's whole claim -- "only the EOG correction differs from phase3b" --
would be false. If S5's gain then vanished, we would not know which change did it.

This matters especially here, because the paper's own argument says the
Riemannian distance is affine-invariant (re-referencing does not move it) while
CSP is NOT. So re-referencing is expected to move the CSP/FBCSP numbers. That is
not a nuisance -- it is a prediction of the paper.

WHAT THIS DOES
--------------
One subject, no permutations, ~1 minute. Measures the two effects separately:

    A = original                    (left mastoid, no EOG correction) = phase3b
    B = average reference only      (no EOG correction)
    C = average reference + EOG regression

    B vs A  ->  how much does re-referencing alone move the data?
    C vs B  ->  how much does the EOG correction alone move the data?

Then it runs the actual reference-cell pipeline (no permutations) under all
three and prints kappa for each, so we can see whether either change is even
large enough to matter before spending 2-6 hours on a permutation test.

Usage:
    conda activate bci
    python probe_eog_reference.py
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import numpy as np
import mne
from moabb.datasets import BNCI2014_001
from mne.decoding import CSP
from mne.preprocessing import EOGRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import cohen_kappa_score

mne.set_log_level("ERROR")

TMIN, TMAX = 0.5, 2.5
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
N_CSP_FB, N_CSP_SINGLE, K_BEST = 4, 6, 8

# S5 is the subject the whole paper turns on. S2 is the control that must stay flat.
PROBE_SUBJECTS = [5, 2]

print(f"mne {mne.__version__} | numpy {np.__version__}", flush=True)
dataset = BNCI2014_001()


def load_raw(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    return mne.concatenate_raws([r.copy() for r in raws])


def variant(raw, mode):
    """Return an EEG-only raw under one of three preprocessing regimes."""
    r = raw.copy()
    if mode == "A_original":
        pass
    elif mode == "B_avgref":
        r.set_eeg_reference("average", projection=True, verbose=False)
        r.apply_proj(verbose=False)
    elif mode == "C_avgref_eog":
        r.set_eeg_reference("average", projection=True, verbose=False)
        r.apply_proj(verbose=False)
        r = EOGRegression(picks="eeg", picks_artifact="eog").fit(r).apply(r)
    else:
        raise ValueError(mode)
    return r.pick(picks="eeg")


def epoch_band(raw, fmin, fmax):
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    ev, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, ev, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def run_reference_cell(raw_tr, raw_te):
    Xtr_b, Xte_b = [], []
    ytr = yte = None
    for lo, hi in BANDS:
        a, ya = epoch_band(raw_tr, lo, hi)
        b, yb = epoch_band(raw_te, lo, hi)
        Xtr_b.append(a); Xte_b.append(b)
        if ytr is None:
            ytr, yte = ya, yb
    ftr, fte = [], []
    for i in range(len(BANDS)):
        c = CSP(n_components=N_CSP_FB, reg=None, log=True).fit(Xtr_b[i], ytr)
        ftr.append(c.transform(Xtr_b[i])); fte.append(c.transform(Xte_b[i]))
    Ftr, Fte = np.concatenate(ftr, 1), np.concatenate(fte, 1)
    sel = SelectKBest(mutual_info_classif, k=min(K_BEST, Ftr.shape[1]))
    lda = LinearDiscriminantAnalysis().fit(sel.fit_transform(Ftr, ytr), ytr)
    k_fb = cohen_kappa_score(yte, lda.predict(sel.transform(Fte)))

    Xs_tr, _ = epoch_band(raw_tr, 8, 30)
    Xs_te, _ = epoch_band(raw_te, 8, 30)
    c = CSP(n_components=N_CSP_SINGLE, reg=None, log=True).fit(Xs_tr, ytr)
    lda2 = LinearDiscriminantAnalysis().fit(c.transform(Xs_tr), ytr)
    k_csp = cohen_kappa_score(yte, lda2.predict(c.transform(Xs_te)))
    return k_fb, k_csp


for subj in PROBE_SUBJECTS:
    print("\n" + "=" * 68)
    print(f"SUBJECT {subj}")
    print("=" * 68, flush=True)

    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr_orig = load_raw(data[sess[0]])
    raw_te_orig = load_raw(data[sess[1]])

    # ---- how much does each step move the DATA? (train session) ----
    A = variant(raw_tr_orig, "A_original").get_data()
    B = variant(raw_tr_orig, "B_avgref").get_data()
    C = variant(raw_tr_orig, "C_avgref_eog").get_data()

    vA = float(np.var(A))
    print(f"\n  data movement (train session, variance fractions):")
    print(f"    B vs A  (re-reference ALONE)  : "
          f"{100*np.var(B-A)/vA:8.4f}%   max|d| = {np.max(np.abs(B-A)):.3e}")
    print(f"    C vs B  (EOG regression ALONE): "
          f"{100*np.var(C-B)/vA:8.4f}%   max|d| = {np.max(np.abs(C-B)):.3e}")
    print(f"    C vs A  (both together)       : "
          f"{100*np.var(C-A)/vA:8.4f}%   max|d| = {np.max(np.abs(C-A)):.3e}")

    if np.var(C - B) / vA < 1e-12:
        print("\n  !! EOG regression moved nothing. It is a no-op here. STOP and"
              "\n  !! find out why before running anything long.", flush=True)

    # ---- does it move the RESULT? ----
    print(f"\n  reference-cell kappa (no permutations):")
    print(f"    {'variant':<16} {'kappa_FBCSP':>12} {'kappa_CSP':>11} "
          f"{'delta':>9} {'trials':>7}")
    for mode in ("A_original", "B_avgref", "C_avgref_eog"):
        tr = variant(raw_tr_orig, mode)
        te = variant(raw_te_orig, mode)
        k_fb, k_csp = run_reference_cell(tr, te)
        d = k_fb - k_csp
        print(f"    {mode:<16} {k_fb:12.4f} {k_csp:11.4f} {d:+9.4f} "
              f"{round(d*216):+7d}", flush=True)

print("""
==================================================================
HOW TO READ THIS
==================================================================
A_original must reproduce phase3b:  S5 -> FBCSP .5463 / CSP .2824 / delta +.2639
  If it does not, this probe is not measuring the same thing as the paper
  and nothing below it means anything.

B vs A tells you the cost of re-referencing. If B's delta is close to A's, the
  re-reference is not doing much and "avg ref + EOG" can be reported as one
  correction bundle -- one extra run, ~1.8h.

If B's delta is far from A's, the two effects are confounded and separating them
  needs both B and C run with permutations -- ~3.6h -- or the comparison has to
  be made against B instead of against phase3b.
""")
