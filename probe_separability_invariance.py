"""
probe_separability_invariance.py — is the Riemannian separability index actually
invariant to the reference choice, on THIS data?

WHY THIS EXISTS
---------------
probe_eog_reference.py measured that switching from the dataset's left-mastoid
reference to an average reference moves ~87.7% of the signal variance, and that
S5's FBCSP-vs-CSP gain drops from +57 trials to +46 trials as a result. The
reference is an arbitrary human choice. CSP moved a lot because of it.

The paper claims the Riemannian separability index does NOT move, because the
affine-invariant distance satisfies

    delta(A P A', A Q A') = delta(P, Q)     for any INVERTIBLE A

That claim has never been tested on this data. It is currently a textbook
property quoted in a glossary, not a measurement. This script measures it.

THE CATCH -- READ THIS BEFORE READING THE OUTPUT
------------------------------------------------
Average referencing is NOT an invertible transform. It is

    X -> (I - (1/n) 11') X

whose matrix has rank n-1, not n. The affine-invariance theorem REQUIRES A to be
invertible, so it does not cover average referencing. The re-referenced
covariance is rank-deficient -> not positive definite -> the geodesic distance's
log(lambda) term hits log(0). OAS shrinkage will paper over this numerically and
return a finite number, but a finite number is not the same as an invariant one.

So there are three possible outcomes and all three are worth knowing:

  1. sep_ratio barely moves while CSP kappa moves a lot
     -> the paper's central methodological claim, demonstrated on real data
        rather than asserted. This is a headline, not an appendix.
  2. sep_ratio moves as much as CSP does
     -> the invariance argument does not survive contact with average
        referencing, and the Methods section has to say so.
  3. sep_ratio moves a little, in a way explained by the rank deficiency
     -> the honest version: invariant in theory for invertible maps, degraded
        here because average referencing is singular. Say exactly that.

To tell 3 apart from 1 and 2, this script also reports the smallest eigenvalue
of the covariances under each variant. If B/C's minimum eigenvalue collapses
toward zero relative to A, the rank deficiency is real and measured, not
speculated.

This runs phase2's separability computation unchanged, under the three
preprocessing variants from probe_eog_reference.py. No permutations. Minutes.

Usage:
    conda activate bci
    python probe_separability_invariance.py

Output:
    probe_separability_invariance.csv
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import numpy as np
import pandas as pd
import mne
from scipy import stats
from moabb.datasets import BNCI2014_001
from mne.preprocessing import EOGRegression
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann

mne.set_log_level("ERROR")

# --- identical to phase2_separability.py ---
FMIN, FMAX = 8.0, 30.0
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
CLASSES = [1, 2, 3, 4]
VARIANTS = ["A_original", "B_avgref", "C_avgref_eog"]

print(f"mne {mne.__version__} | numpy {np.__version__} | pandas {pd.__version__}",
      flush=True)
dataset = BNCI2014_001()


def load_raw(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    return mne.concatenate_raws([r.copy() for r in raws])


def variant(raw, mode):
    """Same three regimes as probe_eog_reference.py. Kept byte-identical in
    behaviour so the two probes can be read against each other."""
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


def get_epochs(raw):
    """phase2's epoching: filter 8-30 once, then epoch."""
    r = raw.copy().filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    ev, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, ev, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def separability_ratio(covs, labels):
    """Copied byte-for-byte from phase2_separability.py, reflow and all.

    Do NOT tidy this. The point of this script is to run THE SAME measure under
    different preprocessing; if the body drifts from phase2's, any difference in
    the output has two possible causes instead of one. There is a check at the
    bottom of this file that compares this function's source against phase2's
    and fails loudly if they diverge.
    """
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
    return between_spread / within_spread, between_spread, within_spread


def _assert_measure_matches_phase2():
    """A probe that silently measures something other than phase2's measure is
    worse than no probe: it produces a clean-looking table about the wrong thing.
    So compare the two function bodies mechanically, before computing anything.
    """
    import inspect
    import re
    try:
        theirs = open("phase2_separability.py", encoding="utf-8").read()
    except FileNotFoundError:
        sys.exit("!! phase2_separability.py not found -- cannot verify that this "
                 "probe measures the same thing. Not proceeding.")
    m = re.search(r"def separability_ratio\(.*?\n(?=\n\S|\nrows|\Z)", theirs, re.S)
    if not m:
        sys.exit("!! could not locate separability_ratio() in phase2_separability.py "
                 "-- cannot verify. Not proceeding.")

    def core(s):
        s = re.sub(r'""".*?"""', "", s, flags=re.S)   # docstrings may differ
        s = re.sub(r"#.*", "", s)                     # comments may differ
        return re.sub(r"\s+", "", s)                  # whitespace may differ

    mine = inspect.getsource(separability_ratio)
    if core(mine) != core(m.group(0)):
        sys.exit(
            "\n!! separability_ratio() in this probe has DIVERGED from the one in\n"
            "!! phase2_separability.py. Any difference this probe reports would be\n"
            "!! attributable to the code change as much as to the preprocessing.\n"
            "!! Reconcile them before trusting a single number. Not proceeding.\n")
    print("CHECK: separability_ratio() matches phase2_separability.py exactly.\n",
          flush=True)


_assert_measure_matches_phase2()

rows = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_orig = load_raw(data[sess[0]])          # phase2 uses the TRAIN session
    line = [f"S{subj}"]
    for mode in VARIANTS:
        X, y = get_epochs(variant(raw_orig, mode))

        # Rank check BEFORE shrinkage: is the covariance actually degenerate?
        # np.cov on one trial, no shrinkage, no rescue.
        raw_cov = np.cov(X[0])
        ev_raw = np.linalg.eigvalsh(raw_cov)
        min_ev_raw = float(ev_raw.min())
        cond_raw = float(ev_raw.max() / ev_raw.min()) if ev_raw.min() > 0 else np.inf

        # The actual pipeline: OAS shrinkage, as phase2 does.
        covs = Covariances(estimator="oas").transform(X)
        ev_oas = np.linalg.eigvalsh(covs[0])
        min_ev_oas = float(ev_oas.min())

        ratio, between, within = separability_ratio(covs, y)
        rows.append(dict(subject=subj, variant=mode, sep_ratio=ratio,
                         between=between, within=within,
                         min_eig_raw=min_ev_raw, cond_raw=cond_raw,
                         min_eig_oas=min_ev_oas))
        line.append(f"{mode}={ratio:.4f}")
    print("  ".join(line), flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/probe_separability_invariance.csv", index=False)

# ---------------------------------------------------------------- verdict
piv = df.pivot(index="subject", columns="variant", values="sep_ratio")

print("\n" + "=" * 72)
print("1. does sep_ratio move when the reference changes?")
print("=" * 72)
print(piv.round(4).to_string())

shift_B = (piv["B_avgref"] - piv["A_original"]).abs()
shift_C = (piv["C_avgref_eog"] - piv["A_original"]).abs()
rel_B = (shift_B / piv["A_original"]).abs()
rel_C = (shift_C / piv["A_original"]).abs()
print(f"\n  |B - A| : mean {shift_B.mean():.4f}  max {shift_B.max():.4f}  "
      f"| relative: mean {100*rel_B.mean():.2f}%  max {100*rel_B.max():.2f}%")
print(f"  |C - A| : mean {shift_C.mean():.4f}  max {shift_C.max():.4f}  "
      f"| relative: mean {100*rel_C.mean():.2f}%  max {100*rel_C.max():.2f}%")

print("\n" + "=" * 72)
print("2. the comparison that matters: sep_ratio vs CSP, same data change")
print("=" * 72)
print("""  From probe_eog_reference.py, the SAME A->B re-reference moved:
      S5  kappa_FBCSP  .5463 -> .4676   (-14.4% relative)
      S5  kappa_CSP    .2824 -> .2546   ( -9.8% relative)
      S5  delta        +57   -> +46 trials""")
if 5 in piv.index:
    a5, b5 = piv.loc[5, "A_original"], piv.loc[5, "B_avgref"]
    print(f"      S5  sep_ratio   {a5:.4f} -> {b5:.4f}   "
          f"({100*(b5-a5)/a5:+.1f}% relative)")

print("\n" + "=" * 72)
print("3. is the average-referenced covariance actually rank-deficient?")
print("   (this is what decides whether 'invariant' is even the right word)")
print("=" * 72)
r = df.groupby("variant")[["min_eig_raw", "cond_raw", "min_eig_oas"]].mean()
print(r.to_string())
print("""
  min_eig_raw is the smallest eigenvalue of ONE trial's covariance with NO
  shrinkage. Average referencing projects out one dimension, so if B/C's
  min_eig_raw collapses toward 0 relative to A while min_eig_oas stays finite,
  then the degeneracy is real and OAS is the only thing hiding it.""")

print("\n" + "=" * 72)
print("4. does the headline correlation survive?")
print("=" * 72)
k = pd.read_csv("results/phase1_results.csv")
k = k[k.subject <= 9].drop_duplicates(subset="subject")
for mode in VARIANTS:
    m = piv[mode].reset_index().merge(k[["subject", "kappa"]], on="subject")
    rr, pp = stats.pearsonr(m[mode], m["kappa"])
    print(f"  {mode:<14} vs phase1 CSP kappa:  r(7) = {rr:.4f}   p = {pp:.6f}")
print("""
  NOTE: phase1's kappa is the A_original kappa. Correlating B/C's sep_ratio
  against A's kappa is a deliberately mismatched comparison -- it asks 'does the
  separability measured under a different reference still predict the decoding
  score we actually reported'. It is NOT a claim that B/C reproduce r = .89.""")

print("\nwrote probe_separability_invariance.csv")
