"""
Phase 3d: does the S5 result survive EOG artifact correction?

WHY THIS EXISTS
---------------
The dataset description (Brunner et al. 2008) is explicit:

    "Since three EOG channels are provided, it is REQUIRED to remove EOG
     artifacts before the subsequent data processing using artifact removal
     techniques such as highpass filtering or linear regression [4]."
    "The EOG channels ... must not be used for classification."

    [4] Schlogl, Keinrath, Zimmermann, Scherer, Leeb, Pfurtscheller (2007).
        A fully automated correction method of EOG artifacts in EEG recordings.
        Clin Neurophysiol 118, 98-104.

phase1/2/3/3b all do `raw.pick(picks="eeg")`, which DROPS the EOG channels.
That satisfies "must not be used for classification". It does NOT satisfy
"remove EOG artifacts". Those are different requirements and we only met one.

The question this answers is not academic. S5 has weak ERD. Weak-signal
subjects are exactly the ones where ocular artifact is most likely to be
mistaken for neural signal, and FBCSP -- which searches 7 bands for whatever
discriminates -- is exactly the method most able to latch onto an ocular
correlate if one exists. If S5's +.264 gain is FBCSP finding eye movement
rather than motor imagery, this script is where that shows up.

WHAT IT IS
----------
An exact re-run of phase3b at the reference cell, with ONE thing changed:
EOG regression is applied to the continuous data before anything else.

    K_BEST=8, N_CSP_FB=4, N_CSP_SINGLE=6, 1000 perms, SEED=0, all 9 subjects

Everything else is identical to phase3b by construction. So any difference in
the output is attributable to the EOG correction and to nothing else.

This is deliberately NOT a second 54-cell grid. A parallel universe of the
whole robustness sweep would double the multiple-comparison surface and add no
argument. One table at the reference cell answers the reviewer completely.

THE CHECK THAT MAKES THIS TRUSTWORTHY
--------------------------------------
The failure mode here is silent: if the regression no-ops (wrong picks, wrong
API, EOG channels already gone), the kappas come out EXACTLY equal to phase3b
and the script prints a clean "EOG makes no difference" -- which would be a lie.
So before any modelling, STEP 1 measures how much the data actually changed and
ABORTS if the answer is "not at all". A check that cannot fail is not a check.

Usage:
    conda activate bci
    nohup caffeinate -is python -u phase3d_eog.py > phase3d_run.log 2>&1 &

Outputs:
    phase3d_eog_permutation.csv     one row per subject (checkpointed)
    phase3d_eog_diagnostics.csv     how much each subject's data changed
    perm_null_delta_eog_S{1..9}.npy
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import numpy as np
import pandas as pd
import mne
import sklearn
import joblib
from joblib import Parallel, delayed
from tqdm import tqdm
from moabb.datasets import BNCI2014_001
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import cohen_kappa_score

mne.set_log_level("ERROR")

# --- Config: MUST be phase3b's reference cell, byte for byte ---
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
N_CSP_FB = 4
N_CSP_SINGLE = 6
K_BEST = 8
N_PERM = 1000
N_JOBS = -1
SEED = 0

print("=== environment (as loaded, not as assumed) ===", flush=True)
print(f"python     {sys.version.split()[0]}")
print(f"platform   {platform.platform()}")
print(f"machine    {platform.machine()}")
print(f"numpy      {np.__version__}")
print(f"mne        {mne.__version__}")
print(f"sklearn    {sklearn.__version__}")
print(f"pandas     {pd.__version__}")
print(f"joblib     {joblib.__version__}")
print(f"n_perm     {N_PERM}   seed {SEED}   n_jobs {N_JOBS}")
print("=" * 46, flush=True)

# --- Do not hand-roll the regression. Use MNE's own implementation: it is
#     maintained, tested, and citable. But do not ASSUME it exists either. ---
try:
    from mne.preprocessing import EOGRegression
    print(f"using mne.preprocessing.EOGRegression (mne {mne.__version__})", flush=True)
except ImportError:
    sys.exit(
        "\n!! mne.preprocessing.EOGRegression is not available in this MNE build.\n"
        "!! Do NOT substitute a hand-written regression here without deciding that\n"
        "!! deliberately -- the whole point of this script is that the correction is\n"
        "!! the standard one. Check the MNE version and stop.\n")

dataset = BNCI2014_001()


def load_raw_session(raws_dict):
    """Concatenate runs. Keeps EOG channels -- that is the entire point."""
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    return mne.concatenate_raws([r.copy() for r in raws])


def correct_eog(raw):
    """Average-reference, then regress the 3 EOG channels out of the 22 EEG ones.

    THE AVERAGE REFERENCE IS NOT OPTIONAL AND NOT COSMETIC.
    mne.preprocessing.EOGRegression refuses to run without it, and it is right
    to: regression weights are only defined relative to a known reference. But
    that means this function changes TWO things versus phase3b, not one:
        (1) mastoid reference -> average reference
        (2) EOG regression
    So this script is 'variant C' from probe_eog_reference.py, and its honest
    comparison target is variant B (avg-ref, no EOG), NOT phase3b (variant A).
    Comparing C against phase3b conflates the two. That comparison is still
    printed at the end because it is the one a reviewer asks for, but it is
    labelled for what it is.

    MEASURED, not assumed (probe_eog_reference.py, probe_rank.py):
      - the re-reference moves ~87.7% of signal variance; the EOG regression
        moves ~3.4%. The re-reference is ~26x the larger effect.
      - the re-reference drops covariance rank 22 -> 21 (9/9 subjects, three
        tolerances). The EOG regression does NOT drop rank further (still 21) --
        it subtracts a regression fit, it does not project out a subspace.
      - OAS shrinkage restores conditioning: raw cond ~1e18 -> oas cond ~1e3.

    Fitted per session on that session's own continuous data. LABEL-FREE -- the
    regression never sees a class label -- so fitting it on the evaluation
    session is not leakage in the sense that matters for the permutation test.
    The permuted labels never touch this step, which is why it is done once per
    subject outside the permutation loop.

    Returns (corrected_raw_eeg_only, diagnostics_dict).
    """
    n_eog = sum(1 for t in raw.get_channel_types() if t == "eog")
    if n_eog == 0:
        raise RuntimeError("no EOG channels in raw -- cannot correct")

    before = raw.copy().pick(picks="eeg").get_data()

    raw = raw.copy()
    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj(verbose=False)
    after_ref = raw.copy().pick(picks="eeg").get_data()

    model = EOGRegression(picks="eeg", picks_artifact="eog").fit(raw)
    raw_c = model.apply(raw.copy())
    after = raw_c.copy().pick(picks="eeg").get_data()

    # How much did each step actually move the data? Reported SEPARATELY,
    # because probe_eog_reference.py showed the re-reference is ~26x the bigger
    # of the two and reporting only the total would hide that.
    var_before = float(np.var(before))
    frac_ref = float(np.var(after_ref - before)) / var_before if var_before else 0.0
    frac_eog = float(np.var(after - after_ref)) / var_before if var_before else 0.0
    frac_both = float(np.var(after - before)) / var_before if var_before else 0.0

    return raw_c.pick(picks="eeg"), dict(
        n_eog=n_eog,
        var_before=var_before,
        frac_var_reref_only=frac_ref,
        frac_var_eog_only=frac_eog,
        frac_variance_removed=frac_both,
        max_abs_change=float(np.max(np.abs(after - before))),
    )


def epoch_band(raw, fmin, fmax):
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands):
    feats_tr, feats_te = [], []
    for bi in range(len(BANDS)):
        csp = CSP(n_components=N_CSP_FB, reg=None, log=True)
        csp.fit(Xtr_bands[bi], ytr)          # supervised -> inside the loop
        feats_tr.append(csp.transform(Xtr_bands[bi]))
        feats_te.append(csp.transform(Xte_bands[bi]))
    Ftr = np.concatenate(feats_tr, axis=1)
    Fte = np.concatenate(feats_te, axis=1)
    sel = SelectKBest(mutual_info_classif, k=min(K_BEST, Ftr.shape[1]))
    Ftr_s = sel.fit_transform(Ftr, ytr)      # supervised -> inside the loop
    Fte_s = sel.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    return lda.predict(Fte_s)


def fit_predict_csp(Xtr_single, ytr, Xte_single):
    csp = CSP(n_components=N_CSP_SINGLE, reg=None, log=True)
    csp.fit(Xtr_single, ytr)
    lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr_single), ytr)
    return lda.predict(csp.transform(Xte_single))


def one_permutation(perm_idx, Xtr_bands, ytr, Xte_bands, yte,
                    Xtr_single, Xte_single):
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)
    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr_perm, Xte_bands)
    pred_csp = fit_predict_csp(Xtr_single, ytr_perm, Xte_single)
    k_fb = cohen_kappa_score(yte, pred_fb)
    k_csp = cohen_kappa_score(yte, pred_csp)
    return k_fb, k_csp, k_fb - k_csp


# ---------------------------------------------------------------- STEP 1
print("\n" + "=" * 66)
print("STEP 1: did the EOG regression actually change the data?")
print("        (if it silently no-ops, everything below is a lie)")
print("=" * 66, flush=True)

diag_rows = []
cache = {}
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    out = {}
    for label, sname in (("train", sess[0]), ("test", sess[1])):
        raw = load_raw_session(data[sname])
        raw_c, d = correct_eog(raw)
        out[label] = raw_c
        diag_rows.append(dict(subject=subj, session=label, **d))
        print(f"S{subj} {label:5s}  re-ref {100*d['frac_var_reref_only']:6.2f}%  "
              f"| EOG {100*d['frac_var_eog_only']:5.2f}%  "
              f"| both {100*d['frac_variance_removed']:6.2f}%", flush=True)
    cache[subj] = out

diag = pd.DataFrame(diag_rows)
diag.to_csv("results/phase3d_eog_diagnostics.csv", index=False)

min_frac = diag.frac_variance_removed.min()
print(f"\nsmallest fraction of variance removed, across all 18 sessions: "
      f"{100*min_frac:.4f}%")
if min_frac < 1e-9:
    sys.exit(
        "\n!! ABORT. At least one session had essentially ZERO change after\n"
        "!! 'correction'. The regression did not run. Any result from this\n"
        "!! script would show 'EOG makes no difference' for the wrong reason.\n"
        "!! Fix the regression before trusting a single number below.\n")
print("PASS -- the data really is different. Proceeding.\n", flush=True)

# ---------------------------------------------------------------- STEP 2
print("=" * 66)
print("STEP 2: phase3b, re-run identically, on EOG-corrected data")
print("=" * 66, flush=True)

rows = []
for subj in SUBJECTS:
    print(f"\n=== Subject {subj} ===", flush=True)
    raw_tr = cache[subj]["train"]
    raw_te = cache[subj]["test"]

    # Filtering is label-independent -> precompute once, identical across perms
    Xtr_bands, Xte_bands = [], []
    ytr = yte = None
    for (lo, hi) in BANDS:
        Xtr_b, ytr_b = epoch_band(raw_tr, lo, hi)
        Xte_b, yte_b = epoch_band(raw_te, lo, hi)
        Xtr_bands.append(Xtr_b)
        Xte_bands.append(Xte_b)
        if ytr is None:
            ytr, yte = ytr_b, yte_b
    Xtr_single, _ = epoch_band(raw_tr, 8, 30)
    Xte_single, _ = epoch_band(raw_te, 8, 30)

    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands)
    pred_csp = fit_predict_csp(Xtr_single, ytr, Xte_single)
    k_fb_obs = cohen_kappa_score(yte, pred_fb)
    k_csp_obs = cohen_kappa_score(yte, pred_csp)
    d_obs = k_fb_obs - k_csp_obs
    print(f"observed: FBCSP={k_fb_obs:.4f} CSP={k_csp_obs:.4f} "
          f"delta={d_obs:+.4f} ({round(d_obs*216):+d} trials)", flush=True)

    out = Parallel(n_jobs=N_JOBS)(
        delayed(one_permutation)(i, Xtr_bands, ytr, Xte_bands, yte,
                                 Xtr_single, Xte_single)
        for i in tqdm(range(N_PERM), desc=f"eog S{subj}", ncols=80))
    k_fb_null = np.array([o[0] for o in out])
    k_csp_null = np.array([o[1] for o in out])
    d_null = np.array([o[2] for o in out])

    p_fb = (np.sum(k_fb_null >= k_fb_obs) + 1) / (N_PERM + 1)
    p_csp = (np.sum(k_csp_null >= k_csp_obs) + 1) / (N_PERM + 1)
    p_delta = (np.sum(d_null >= d_obs) + 1) / (N_PERM + 1)

    rows.append(dict(subject=subj, kappa_fbcsp=k_fb_obs, kappa_csp=k_csp_obs,
                     delta=d_obs, delta_trials=round(d_obs * 216),
                     p_fbcsp=p_fb, p_csp=p_csp, p_delta=p_delta,
                     n_null_ge_obs=int(np.sum(d_null >= d_obs)),
                     null_delta_mean=float(d_null.mean()),
                     null_delta_max=float(d_null.max()),
                     null_delta_p95=float(np.percentile(d_null, 95))))
    print(f"p_delta={p_delta:.4f}  (#null>=obs = {int(np.sum(d_null>=d_obs))})",
          flush=True)
    np.save(f"permutation_nulls/perm_null_delta_eog_S{subj}.npy", d_null)

    pd.DataFrame(rows).to_csv("results/phase3d_eog_permutation.csv", index=False)
    print(f"  [checkpoint] {len(rows)}/9 rows saved", flush=True)

df = pd.DataFrame(rows)

# ---------------------------------------------------------------- STEP 3
print("\n" + "=" * 66)
print("STEP 3: EOG-corrected vs original (phase3b)")
print("=" * 66)
print(df.round(4).to_string(index=False))

if os.path.exists("phase3b_permutation.csv"):
    b = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
    e = df.set_index("subject")
    print("\n--- delta: original -> EOG-corrected ---")
    print(f"{'subj':>5} {'orig':>9} {'eog':>9} {'shift':>9} "
          f"{'p_orig':>8} {'p_eog':>8}")
    for s in SUBJECTS:
        sh = e.loc[s, "delta"] - b.loc[s, "delta"]
        print(f"S{s:<4} {b.loc[s,'delta']:+9.4f} {e.loc[s,'delta']:+9.4f} "
              f"{sh:+9.4f} {b.loc[s,'p_delta']:8.4f} {e.loc[s,'p_delta']:8.4f}")

    ALPHA_BONF = 0.05 / 9      # 9 subjects tested; uncorrected .05 is not the test
    sig_o = sorted(b[b.p_delta < ALPHA_BONF].index.tolist())
    sig_e = sorted(e[e.p_delta < ALPHA_BONF].index.tolist())
    print(f"\nBonferroni alpha = .05/9 = {ALPHA_BONF:.5f}")
    print(f"  significant in phase3b (variant A, mastoid, no EOG) : {sig_o}")
    print(f"  significant here       (variant C, avgref + EOG)    : {sig_e}")
    print(f"\n  at floor (0/1000) here : "
          f"{sorted(e[e.n_null_ge_obs == 0].index.tolist())}")

    print("""
  ⚠️ THIS COMPARISON IS CONFOUNDED AND YOU MUST SAY SO.
     A -> C changes the reference AND removes EOG. probe_eog_reference.py
     measured that the re-reference alone accounts for ~87.7% of the data
     movement and already took S5 from +57 to +46 trials before EOG did
     anything. So a drop from A to C is NOT evidence that the gain was ocular.
     The clean attribution needs variant B (avg-ref, no EOG) run with
     permutations too. That has not been done.""")

    if sig_e == [5]:
        print("""
  => S5 survives the full correction as the only significant gain, Bonferroni
     corrected. 'You never removed the ocular artifact the dataset asked for'
     is now answered with a number. The confound above does not threaten this
     reading -- if anything it means the true EOG-only cost is smaller than the
     A->C drop suggests.""")
    elif 5 not in sig_e:
        print("""
  => 🔴 S5 DOES NOT SURVIVE. Do not report the uncorrected result as the
     finding. But do NOT conclude 'the gain was ocular' either -- that is the
     confound above. It could be the re-reference. Run variant B before
     attributing this to anything.""")
    else:
        print("""
  => Mixed. S5 survives but is no longer alone. Read the table before writing.
     Also check S6 specifically: phase1c_variants.py measured its CSP baseline
     falling 14 trials under variant C (.2685 -> .2037). Delta = FBCSP - CSP, so
     a collapsed baseline inflates delta. An S6 that turns significant here is a
     baseline artefact until proven otherwise.""")
else:
    print("\n!! phase3b_permutation.csv not found -- cannot compare. "
          "The EOG numbers above stand alone and mean little without it.")

print("\nwrote phase3d_eog_permutation.csv, phase3d_eog_diagnostics.csv")
