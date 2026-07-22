"""
phase1c_variants.py — phase1's CSP+LDA baseline under the three preprocessing
variants, so the separability-vs-kappa correlation can be reported MATCHED.

WHY THIS EXISTS -- this is fixing my own error
-----------------------------------------------
probe_separability_invariance.py reported:

    A_original     vs phase1 CSP kappa:  r(7) = .8881
    B_avgref       vs phase1 CSP kappa:  r(7) = .8712
    C_avgref_eog   vs phase1 CSP kappa:  r(7) = .8675

The last two are MISMATCHED. phase1's kappa is the A_original kappa. Correlating
B's separability against A's kappa asks a question nobody wants the answer to.
The correlation that would actually go in a paper is B's separability against
B's kappa -- the same data, the same preprocessing, both sides.

That correlation could not be computed, because phase1 was never run under B or
C. This script runs it. Nine subjects, no permutations, minutes.

THE CHECK THAT MAKES THIS TRUSTWORTHY
--------------------------------------
A_original must reproduce phase1_results.csv to within 1e-12, per subject. If it
does not, this script is not phase1 and its B/C numbers describe some other
pipeline. It exits non-zero rather than print a table.

ORDER MATTERS AND IS EASY TO GET SILENTLY WRONG
------------------------------------------------
phase1_baseline.py does, in this exact order:
    concatenate runs -> pick(eeg) -> filter(8-30) -> events -> epochs
The pick comes BEFORE the filter. For variants B and C the reference change and
the EOG regression need the EOG channels, so they must happen BEFORE the pick:
    concatenate -> [set_eeg_reference / EOGRegression] -> pick(eeg) -> filter
Variant A inserts nothing, so it collapses back to phase1's exact order. That is
what the reproduction check above is really testing.

Usage:
    conda activate bci
    python phase1c_variants.py

Output:
    phase1c_variants.csv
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
from mne.decoding import CSP
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score

mne.set_log_level("ERROR")

# --- identical to phase1_baseline.py ---
FMIN, FMAX = 8.0, 30.0
TMIN, TMAX = 0.5, 2.5
N_CSP = 6
SUBJECTS = list(range(1, 10))
VARIANTS = ["A_original", "B_avgref", "C_avgref_eog"]

print(f"mne {mne.__version__} | numpy {np.__version__} | pandas {pd.__version__}",
      flush=True)
dataset = BNCI2014_001()


def get_epochs_for_session(raws_dict, mode):
    """phase1's get_epochs_for_session, with the variant transform inserted at
    the only place it can go: after concatenation, before the EOG channels are
    dropped. Everything downstream is phase1's order, untouched."""
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])

    if mode == "A_original":
        pass
    elif mode == "B_avgref":
        raw.set_eeg_reference("average", projection=True, verbose=False)
        raw.apply_proj(verbose=False)
    elif mode == "C_avgref_eog":
        raw.set_eeg_reference("average", projection=True, verbose=False)
        raw.apply_proj(verbose=False)
        raw = EOGRegression(picks="eeg", picks_artifact="eog").fit(raw).apply(raw)
    else:
        raise ValueError(mode)

    raw.pick(picks="eeg")                      # phase1: pick BEFORE filter
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(raw, verbose=False)
    return mne.Epochs(raw, events, event_id=None, tmin=TMIN, tmax=TMAX,
                      baseline=None, preload=True, verbose=False)


rows = []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    line = [f"S{subj}"]
    for mode in VARIANTS:
        tr = get_epochs_for_session(data[sess[0]], mode)
        te = get_epochs_for_session(data[sess[1]], mode)
        Xtr, ytr = tr.get_data(copy=False), tr.events[:, -1]
        Xte, yte = te.get_data(copy=False), te.events[:, -1]

        clf = Pipeline([
            ("csp", CSP(n_components=N_CSP, reg=None, log=True)),
            ("lda", LinearDiscriminantAnalysis()),
        ])
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = accuracy_score(yte, pred)
        kap = cohen_kappa_score(yte, pred)
        rows.append(dict(subject=subj, variant=mode, accuracy=acc, kappa=kap,
                         n_train=len(ytr), n_test=len(yte)))
        line.append(f"{mode}={kap:.4f}")
    print("  ".join(line), flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/phase1c_variants.csv", index=False)

# ---------------------------------------------------------------- the check
print("\n" + "=" * 72)
print("CHECK: does A_original reproduce phase1_results.csv?")
print("=" * 72)
if not os.path.exists("phase1_results.csv"):
    sys.exit("!! phase1_results.csv missing -- cannot verify. Not proceeding.")
p1 = pd.read_csv("results/phase1_results.csv")
p1 = p1[p1.subject <= 9].drop_duplicates(subset="subject").set_index("subject")
a = df[df.variant == "A_original"].set_index("subject")
ok = True
for s in SUBJECTS:
    d = abs(a.loc[s, "kappa"] - p1.loc[s, "kappa"])
    good = d < 1e-12
    ok &= good
    print(f"  S{s}  this={a.loc[s,'kappa']:.6f}  phase1={p1.loc[s,'kappa']:.6f}  "
          f"diff={d:.2e}  {'OK' if good else 'MISMATCH'}")
if not ok:
    sys.exit("\n!! A_original does NOT reproduce phase1. This script is running a\n"
             "!! different pipeline than the paper. The B/C numbers below would\n"
             "!! describe something else. Fix before reading further.\n")
print("\nPASS -- A_original is phase1.\n")

# ---------------------------------------------------------------- kappa
print("=" * 72)
print("1. how much does the CSP+LDA kappa move?")
print("=" * 72)
kp = df.pivot(index="subject", columns="variant", values="kappa")
kp["B-A_trials"] = ((kp.B_avgref - kp.A_original) * 216).round().astype(int)
kp["C-A_trials"] = ((kp.C_avgref_eog - kp.A_original) * 216).round().astype(int)
print(kp.round(4).to_string())
rel_B = ((kp.B_avgref - kp.A_original).abs() / kp.A_original)
print(f"\n  |B-A| relative: mean {100*rel_B.mean():.2f}%  max {100*rel_B.max():.2f}%")

# ---------------------------------------------------------------- matched r
print("\n" + "=" * 72)
print("2. THE MATCHED CORRELATION (this is the fix)")
print("=" * 72)
sep = pd.read_csv("results/probe_separability_invariance.csv").pivot(
    index="subject", columns="variant", values="sep_ratio")
print(f"  {'variant':<14} {'r(7)':>9} {'p':>10}   sep and kappa from the SAME data")
for mode in VARIANTS:
    r, p = stats.pearsonr(sep[mode], kp[mode])
    print(f"  {mode:<14} {r:9.4f} {p:10.6f}")

print("\n  --- for contrast, the MISMATCHED version I reported before ---")
for mode in VARIANTS:
    r, p = stats.pearsonr(sep[mode], kp["A_original"])
    print(f"  {mode:<14} sep vs A's kappa:  r(7) = {r:.4f}  p = {p:.6f}")

# ---------------------------------------------------------------- summary
print("\n" + "=" * 72)
print("3. the sentence this licenses")
print("=" * 72)
s5_sep = (sep.loc[5, "B_avgref"] - sep.loc[5, "A_original"]) / sep.loc[5, "A_original"]
s5_kap = (kp.loc[5, "B_avgref"] - kp.loc[5, "A_original"]) / kp.loc[5, "A_original"]
print(f"  Under the SAME A->B re-reference, for S5:")
print(f"    CSP+LDA kappa   moved {100*s5_kap:+.1f}%")
print(f"    separability    moved {100*s5_sep:+.1f}%")
if abs(s5_sep) > 1e-12:
    print(f"    ratio           {abs(s5_kap/s5_sep):.1f}x more stable")
print("""
  Across all 9, compare the two 'relative movement' lines above against
  probe_separability_invariance.py's |B-A| mean 2.85% / max 7.61%.

  Do NOT write 'invariant'. Average referencing is rank-deficient (cond_raw goes
  from ~1e4 to ~1e16, min eigenvalues go negative) so the affine-invariance
  theorem does not apply. Write the measured numbers instead.""")
print("\nwrote phase1c_variants.csv")
