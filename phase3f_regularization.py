"""
Phase 3f: does S5's dissociation survive CSP covariance regularization?

WHY THIS EXISTS
---------------
outside review item 5 + explain.md §11 (yellow): the CSP covariance
regularization is currently reg=None. reg='ledoit_wolf' is the one remaining
knob flagged as "potentially conclusion-changing and not yet verified." The
main analysis stays reg=None (it matches Ang 2012 and is variant A) -- this is a
ROBUSTNESS CHECK, not a change of the main analysis. The question is only:

    if we HAD regularized the CSP covariances, would S5 still be the subject
    whose FBCSP-vs-CSP gain is significant, and S2/S6 still flat?

Rigor over conclusion: if the dissociation is knob-dependent, it is better to
find that here than to have written the Discussion on top of it.

WHAT reg CHANGES (and what it does NOT)
---------------------------------------
`reg` is MNE CSP's covariance regularization for the class covariances inside
CSP. It affects phase1/phase3-style CSP+LDA and FBCSP pipelines. It does NOT
touch phase2's Riemannian separability, which uses Covariances(estimator="oas")
-- a separate estimator on a separate quantity. So this script tests the
DECODING side (the Δκ that the diagnosis's second step rests on), which is
exactly the part the review flagged.

TWO TIERS
---------
Tier 1 (default, minutes): observed κ_FBCSP, κ_CSP, Δκ for all 9 subjects, under
BOTH reg=None and reg='ledoit_wolf'. No permutations. Answers "do the observed
gains move?" cheaply. If S5's ~+.26 and S2/S6's ~0 are stable, the dissociation
almost certainly survives.

Tier 2 (--permute, ~1.8h): full paired permutation at reg='ledoit_wolf',
reference cell, 1000 perms, all 9 subjects. Confirms the significance verdict.
Run only if Tier 1 looks stable or borderline.

THE CHECK THAT MAKES THIS TRUSTWORTHY
--------------------------------------
reg=None here MUST reproduce phase3b_permutation.csv's observed κ to within
1e-12, per subject. If it does not, this is not the same pipeline as phase3b and
its reg='ledoit_wolf' numbers describe something else -- it exits non-zero
rather than print a table.

Usage:
    conda activate bci
    python phase3f_regularization.py                 # Tier 1, minutes
    python phase3f_regularization.py --permute        # Tier 2, ~1.8h (run overnight)

Outputs:
    phase3f_regularization_observed.csv
    phase3f_regularization_permutation.csv   (only with --permute)
    perm_null_delta_lw_S{1..9}.npy            (only with --permute)
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import argparse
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

# --- Config: phase3b reference cell, byte for byte. Only `reg` is swept. ---
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
N_CSP_FB = 4
N_CSP_SINGLE = 6
K_BEST = 8
N_PERM = 1000
N_JOBS = -1
SEED = 0

REG_SETTINGS = {"none": None, "ledoit_wolf": "ledoit_wolf"}

print("=== environment (as loaded, not as assumed) ===", flush=True)
print(f"python {sys.version.split()[0]} | platform {platform.platform()}")
print(f"mne {mne.__version__} | sklearn {sklearn.__version__} | numpy {np.__version__} "
      f"| pandas {pd.__version__} | joblib {joblib.__version__}")
print(f"n_perm {N_PERM} | seed {SEED} | main analysis stays reg=None (variant A)")
print("=" * 46, flush=True)

dataset = BNCI2014_001()


def load_raw_session(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")            # variant A: mastoid reference, drop EOG
    return raw


def epoch_band(raw, fmin, fmax):
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands, reg):
    feats_tr, feats_te = [], []
    for bi in range(len(BANDS)):
        csp = CSP(n_components=N_CSP_FB, reg=reg, log=True)
        csp.fit(Xtr_bands[bi], ytr)
        feats_tr.append(csp.transform(Xtr_bands[bi]))
        feats_te.append(csp.transform(Xte_bands[bi]))
    Ftr = np.concatenate(feats_tr, axis=1)
    Fte = np.concatenate(feats_te, axis=1)
    sel = SelectKBest(mutual_info_classif, k=min(K_BEST, Ftr.shape[1]))
    Ftr_s = sel.fit_transform(Ftr, ytr)
    Fte_s = sel.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    return lda.predict(Fte_s)


def fit_predict_csp(Xtr_single, ytr, Xte_single, reg):
    csp = CSP(n_components=N_CSP_SINGLE, reg=reg, log=True)
    csp.fit(Xtr_single, ytr)
    lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr_single), ytr)
    return lda.predict(csp.transform(Xte_single))


def load_subject(subj):
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr = load_raw_session(data[sess[0]])
    raw_te = load_raw_session(data[sess[1]])
    Xtr_bands, Xte_bands = [], []
    ytr = yte = None
    for (lo, hi) in BANDS:
        a, ya = epoch_band(raw_tr, lo, hi)
        b, yb = epoch_band(raw_te, lo, hi)
        Xtr_bands.append(a); Xte_bands.append(b)
        if ytr is None:
            ytr, yte = ya, yb
    Xtr_single, _ = epoch_band(raw_tr, 8, 30)
    Xte_single, _ = epoch_band(raw_te, 8, 30)
    return Xtr_bands, Xte_bands, Xtr_single, Xte_single, ytr, yte


def observed(Xtr_bands, ytr, Xte_bands, yte, Xtr_single, Xte_single, reg):
    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands, reg)
    pred_csp = fit_predict_csp(Xtr_single, ytr, Xte_single, reg)
    return (cohen_kappa_score(yte, pred_fb),
            cohen_kappa_score(yte, pred_csp))


# ---------------------------------------------------------------- Tier 1
def run_observed():
    rows = []
    cache = {}
    for subj in SUBJECTS:
        Xtr_b, Xte_b, Xtr_s, Xte_s, ytr, yte = load_subject(subj)
        cache[subj] = (Xtr_b, Xte_b, Xtr_s, Xte_s, ytr, yte)
        for name, reg in REG_SETTINGS.items():
            k_fb, k_csp = observed(Xtr_b, ytr, Xte_b, yte, Xtr_s, Xte_s, reg)
            rows.append(dict(subject=subj, reg=name,
                             kappa_fbcsp=k_fb, kappa_csp=k_csp,
                             delta=k_fb - k_csp, delta_trials=round((k_fb - k_csp) * 216)))
        print(f"S{subj} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/phase3f_regularization_observed.csv", index=False)
    return df, cache


def check_reproduces_phase3b(df):
    print("\n" + "=" * 60)
    print("CHECK: reg=None reproduces phase3b observed kappa?")
    print("=" * 60)
    if not os.path.exists("phase3b_permutation.csv"):
        print("!! phase3b_permutation.csv missing -- cannot verify. Stop.")
        return False
    p3b = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
    ref = df[df.reg == "none"].set_index("subject")
    ok = True
    for s in SUBJECTS:
        dfb = abs(ref.loc[s, "kappa_fbcsp"] - p3b.loc[s, "kappa_fbcsp"])
        dcs = abs(ref.loc[s, "kappa_csp"] - p3b.loc[s, "kappa_csp"])
        good = dfb < 1e-12 and dcs < 1e-12
        ok &= good
        print(f"S{s}: dFB={dfb:.1e} dCSP={dcs:.1e} {'OK' if good else 'MISMATCH'}")
    print("\n" + ("PASS -- same pipeline as phase3b." if ok else
                  "FAIL -- reg=None does NOT reproduce phase3b. Do not trust the LW column."))
    return ok


def report_observed(df):
    print("\n" + "=" * 66)
    print("TIER 1: does the observed dissociation survive ledoit_wolf?")
    print("=" * 66)
    piv = df.pivot(index="subject", columns="reg", values="delta")
    piv["shift"] = piv["ledoit_wolf"] - piv["none"]
    piv["none_trials"] = (piv["none"] * 216).round().astype(int)
    piv["lw_trials"] = (piv["ledoit_wolf"] * 216).round().astype(int)
    print(f"\n{'subj':>5} {'Δκ reg=None':>12} {'Δκ ledoit':>12} {'shift':>9} "
          f"{'trials None→LW':>16}")
    for s in SUBJECTS:
        print(f"S{s:<4} {piv.loc[s,'none']:+12.4f} {piv.loc[s,'ledoit_wolf']:+12.4f} "
              f"{piv.loc[s,'shift']:+9.4f}   {piv.loc[s,'none_trials']:+d} → "
              f"{piv.loc[s,'lw_trials']:+d}")

    print("\n--- the three that matter ---")
    for s in (5, 2, 6):
        n, l = piv.loc[s, "none"], piv.loc[s, "ledoit_wolf"]
        print(f"  S{s}: Δκ {n:+.4f} → {l:+.4f}  ({round(n*216):+d} → {round(l*216):+d} trials)")
    s5 = piv.loc[5]
    others_max = piv.loc[[x for x in SUBJECTS if x != 5], "ledoit_wolf"].max()
    print(f"\n  under ledoit_wolf: S5 Δκ = {s5['ledoit_wolf']:+.4f}; "
          f"next largest (any other subject) = {others_max:+.4f}")
    if s5["ledoit_wolf"] > others_max and s5["ledoit_wolf"] > 0.15:
        print("  => S5 still stands well clear. Dissociation looks robust to "
              "regularization.\n     Run --permute to confirm the significance verdict.")
    else:
        print("  => 🔴 S5's lead SHRINKS under regularization. The dissociation may be "
              "knob-dependent.\n     Run --permute and read the verdict before writing "
              "anything on this.")
    print("\nwrote phase3f_regularization_observed.csv")


# ---------------------------------------------------------------- Tier 2
def one_permutation(perm_idx, Xtr_b, ytr, Xte_b, yte, Xtr_s, Xte_s, reg):
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)
    pred_fb = fit_predict_fbcsp(Xtr_b, ytr_perm, Xte_b, reg)
    pred_csp = fit_predict_csp(Xtr_s, ytr_perm, Xte_s, reg)
    k_fb = cohen_kappa_score(yte, pred_fb)
    k_csp = cohen_kappa_score(yte, pred_csp)
    return k_fb - k_csp


def run_permutation(cache):
    reg = REG_SETTINGS["ledoit_wolf"]
    rows = []
    for subj in SUBJECTS:
        print(f"\n=== Subject {subj} (ledoit_wolf) ===", flush=True)
        Xtr_b, Xte_b, Xtr_s, Xte_s, ytr, yte = cache[subj]
        k_fb, k_csp = observed(Xtr_b, ytr, Xte_b, yte, Xtr_s, Xte_s, reg)
        d_obs = k_fb - k_csp
        print(f"observed: FBCSP={k_fb:.4f} CSP={k_csp:.4f} delta={d_obs:+.4f}", flush=True)
        out = Parallel(n_jobs=N_JOBS)(
            delayed(one_permutation)(i, Xtr_b, ytr, Xte_b, yte, Xtr_s, Xte_s, reg)
            for i in tqdm(range(N_PERM), desc=f"lw S{subj}", ncols=80))
        d_null = np.array(out)
        p_delta = (np.sum(d_null >= d_obs) + 1) / (N_PERM + 1)
        rows.append(dict(subject=subj, kappa_fbcsp=k_fb, kappa_csp=k_csp, delta=d_obs,
                         p_delta=p_delta, n_null_ge_obs=int(np.sum(d_null >= d_obs)),
                         null_delta_max=float(d_null.max()),
                         null_delta_p95=float(np.percentile(d_null, 95))))
        np.save(f"permutation_nulls/perm_null_delta_lw_S{subj}.npy", d_null)
        pd.DataFrame(rows).to_csv("results/phase3f_regularization_permutation.csv", index=False)
        print(f"p_delta={p_delta:.4f} (#null>=obs={int(np.sum(d_null>=d_obs))})  [checkpoint]",
              flush=True)

    df = pd.DataFrame(rows)
    ALPHA = 0.05 / 9
    sig = sorted(df[df.p_delta < ALPHA].subject.tolist())
    floor = sorted(df[df.n_null_ge_obs == 0].subject.tolist())
    print("\n" + "=" * 60)
    print("TIER 2 VERDICT (ledoit_wolf)")
    print("=" * 60)
    print(df.round(4).to_string(index=False))
    print(f"\nBonferroni alpha = .05/9 = {ALPHA:.5f}")
    print(f"  significant under ledoit_wolf : {sig}   (phase3b variant A: [5])")
    print(f"  at floor (0/1000)             : {floor}")
    if 5 in floor:
        print("\n=> S5 still at the floor under regularization. Write "
              "'robust to CSP regularization'.")
    else:
        print("\n=> 🔴 S5 no longer at the floor. Regularization moved the result. "
              "Report this honestly.")
    print("\nwrote phase3f_regularization_permutation.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--permute", action="store_true",
                    help="Tier 2: full paired permutation at reg='ledoit_wolf'. ~1.8h.")
    args = ap.parse_args()

    df, cache = run_observed()
    if not check_reproduces_phase3b(df):
        sys.exit(1)
    report_observed(df)
    if args.permute:
        run_permutation(cache)
