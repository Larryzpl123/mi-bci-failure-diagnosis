"""
Phase 3c: Hyperparameter robustness of the FBCSP-vs-CSP gain.

WHY THIS EXISTS
---------------
phase3b established that S5 is the only subject with a significant gain, at
ONE hyperparameter setting: K_BEST=8, N_CSP_FB=4, N_CSP_SINGLE=6. Those values
are hardcoded and were never justified. The obvious reviewer question is:

    "How did you choose 8? How many values did you try before 8 worked?"

There is no answer to that right now. This script produces one: sweep the grid
and show what the observed gain looks like EVERYWHERE, for ALL NINE subjects.

The claim under test is NOT "S5's gain is large" -- it is:
    "S5 is separable from S2/S6, and this does not depend on the hyperparameters."

If S5's gain is the largest by a wide margin across the whole grid and nobody
else ever approaches it, the cherry-picking objection dies without needing 54
permutation tests. If it does NOT survive, that is a finding and it must be
known now, not when a reviewer finds it.

DESIGN
------
Tier 1 (this script, cheap, ~minutes): observed kappa across the full grid, all
9 subjects, no permutations. Answers "what is the shape of the gain surface?"

Tier 2 (--permute, expensive, hours): full 9-subject paired permutation test at
PRE-DECLARED alternative settings. The settings are fixed in ALT_SETTINGS below
BEFORE looking at Tier 1 output -- otherwise choosing them after seeing the grid
is the exact post-hoc selection this script is meant to rule out.

COST CONTROL (why this is minutes and not hours)
------------------------------------------------
  - Filtering is label-independent -> precomputed once per subject.
  - A CSP fit does not depend on K_BEST. So for each N_CSP_FB we fit the 7 band
    CSPs ONCE, then sweep every K_BEST on the resulting feature matrix with only
    a selector+LDA refit (milliseconds).
  -> per subject: len(N_CSP_FB_GRID)*7 + len(N_CSP_SINGLE_GRID) CSP fits total,
     instead of one fit per grid cell.

THE CHECK THAT MAKES THIS TRUSTWORTHY
--------------------------------------
The grid contains phase3b's exact setting (8, 4, 6). If this script's value at
that cell does not reproduce phase3b_permutation.csv to within 1e-12, the sweep
is measuring something other than what the paper measured, and the script exits
non-zero. A sweep that cannot disagree with phase3b is not a check.

Usage:
    conda activate bci
    python phase3c_robustness.py                 # Tier 1, ~minutes
    python phase3c_robustness.py --permute       # Tier 2, hours. Run overnight.

Outputs:
    phase3c_grid.csv                 one row per (subject, K_BEST, N_CSP_FB, N_CSP_SINGLE)
    phase3c_alt_permutation.csv      only with --permute
    perm_null_delta_alt{i}_S{j}.npy  only with --permute
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import argparse
import itertools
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

# --- Config: the non-swept parts MUST match phase1/phase3/phase3b exactly ---
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
SEED = 0
N_PERM = 1000
N_JOBS = -1

# --- The reference cell: what phase3b actually ran. Must be IN the grid. ---
REF_K_BEST, REF_N_CSP_FB, REF_N_CSP_SINGLE = 8, 4, 6

# --- The grid ---
K_BEST_GRID = [4, 6, 8, 12, 16, 20]
N_CSP_FB_GRID = [2, 4, 6]
N_CSP_SINGLE_GRID = [4, 6, 8]

# --- Tier 2 settings. DECLARED BEFORE LOOKING AT TIER 1 OUTPUT. ---
#     Two corners of the grid, deliberately not near the reference cell:
#     one starved of features, one over-supplied.
ALT_SETTINGS = [
    dict(k_best=4,  n_csp_fb=2, n_csp_single=4),   # minimal capacity
    dict(k_best=16, n_csp_fb=6, n_csp_single=8),   # maximal capacity
]

assert REF_K_BEST in K_BEST_GRID
assert REF_N_CSP_FB in N_CSP_FB_GRID
assert REF_N_CSP_SINGLE in N_CSP_SINGLE_GRID


def banner():
    print("=== environment (as loaded, not as assumed) ===", flush=True)
    print(f"python     {sys.version.split()[0]}", flush=True)
    print(f"platform   {platform.platform()}", flush=True)
    print(f"machine    {platform.machine()}", flush=True)
    print(f"numpy      {np.__version__}", flush=True)
    print(f"mne        {mne.__version__}", flush=True)
    print(f"sklearn    {sklearn.__version__}", flush=True)
    print(f"pandas     {pd.__version__}", flush=True)
    print(f"joblib     {joblib.__version__}", flush=True)
    print(f"seed       {SEED}", flush=True)
    print("=" * 46, flush=True)


dataset = BNCI2014_001()


def load_raw_session(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    return raw


def epoch_band(raw, fmin, fmax):
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def load_subject(subj):
    """Filter once per subject. Label-independent, so it is reusable across the
    whole grid AND across every permutation."""
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr = load_raw_session(data[sess[0]])
    raw_te = load_raw_session(data[sess[1]])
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
    return Xtr_bands, Xte_bands, Xtr_single, Xte_single, ytr, yte


def fbcsp_features(Xtr_bands, ytr, Xte_bands, n_csp_fb):
    """Fit the 7 band CSPs and return the stacked feature matrices.
    Does NOT depend on K_BEST -- that is the whole cost saving."""
    feats_tr, feats_te = [], []
    for bi in range(len(BANDS)):
        csp = CSP(n_components=n_csp_fb, reg=None, log=True)
        csp.fit(Xtr_bands[bi], ytr)
        feats_tr.append(csp.transform(Xtr_bands[bi]))
        feats_te.append(csp.transform(Xte_bands[bi]))
    return np.concatenate(feats_tr, axis=1), np.concatenate(feats_te, axis=1)


def select_and_lda(Ftr, ytr, Fte, yte, k_best):
    """Cheap tail of the FBCSP pipeline. Returns (kappa, effective_k)."""
    k_eff = min(k_best, Ftr.shape[1])
    sel = SelectKBest(mutual_info_classif, k=k_eff)
    Ftr_s = sel.fit_transform(Ftr, ytr)
    Fte_s = sel.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    return cohen_kappa_score(yte, lda.predict(Fte_s)), k_eff


def fit_predict_csp(Xtr_single, ytr, Xte_single, n_csp_single):
    csp = CSP(n_components=n_csp_single, reg=None, log=True)
    csp.fit(Xtr_single, ytr)
    lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr_single), ytr)
    return lda.predict(csp.transform(Xte_single))


# ---------------------------------------------------------------- Tier 1
def run_grid():
    rows = []
    for subj in SUBJECTS:
        print(f"\n=== Subject {subj} ===", flush=True)
        Xtr_b, Xte_b, Xtr_s, Xte_s, ytr, yte = load_subject(subj)

        # single-band baselines: one CSP fit per N_CSP_SINGLE
        kappa_csp_by_n = {}
        for n_single in N_CSP_SINGLE_GRID:
            pred = fit_predict_csp(Xtr_s, ytr, Xte_s, n_single)
            kappa_csp_by_n[n_single] = cohen_kappa_score(yte, pred)

        # FBCSP: one set of CSP fits per N_CSP_FB, then sweep K_BEST cheaply
        for n_fb in N_CSP_FB_GRID:
            Ftr, Fte = fbcsp_features(Xtr_b, ytr, Xte_b, n_fb)
            for k in K_BEST_GRID:
                kappa_fb, k_eff = select_and_lda(Ftr, ytr, Fte, yte, k)
                for n_single in N_CSP_SINGLE_GRID:
                    kappa_csp = kappa_csp_by_n[n_single]
                    rows.append(dict(
                        subject=subj, k_best=k, k_effective=k_eff,
                        n_csp_fb=n_fb, n_csp_single=n_single,
                        n_features_total=Ftr.shape[1],
                        kappa_fbcsp=kappa_fb, kappa_csp=kappa_csp,
                        delta=kappa_fb - kappa_csp,
                        delta_trials=round((kappa_fb - kappa_csp) * 216),
                        is_reference=(k == REF_K_BEST and n_fb == REF_N_CSP_FB
                                      and n_single == REF_N_CSP_SINGLE),
                    ))
            print(f"  n_csp_fb={n_fb} ({Ftr.shape[1]} feats) done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("results/phase3c_grid.csv", index=False)
    return df


def verify_against_phase3b(df):
    """A sweep that cannot disagree with phase3b is not a check."""
    print("\n" + "=" * 60)
    print("CHECK: does the reference cell reproduce phase3b?")
    print("=" * 60, flush=True)
    if not os.path.exists("phase3b_permutation.csv"):
        print("!! phase3b_permutation.csv not found -- CANNOT VERIFY. Not proceeding.")
        return False
    ref = df[df.is_reference].set_index("subject")
    p3b = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
    ok = True
    print(f"{'subj':>5} {'this_fb':>9} {'p3b_fb':>9} {'this_csp':>9} {'p3b_csp':>9}  {'':>6}")
    for s in SUBJECTS:
        dfb = abs(ref.loc[s, "kappa_fbcsp"] - p3b.loc[s, "kappa_fbcsp"])
        dcs = abs(ref.loc[s, "kappa_csp"] - p3b.loc[s, "kappa_csp"])
        good = dfb < 1e-12 and dcs < 1e-12
        ok &= good
        print(f"S{s:<4} {ref.loc[s,'kappa_fbcsp']:9.4f} {p3b.loc[s,'kappa_fbcsp']:9.4f} "
              f"{ref.loc[s,'kappa_csp']:9.4f} {p3b.loc[s,'kappa_csp']:9.4f}  "
              f"{'OK' if good else 'MISMATCH':>8}")
    print("\n" + ("PASS -- the grid measures what phase3b measured."
                  if ok else
                  "FAIL -- the reference cell does NOT reproduce phase3b.\n"
                  "        Do NOT report this sweep. Find the discrepancy first."))
    return ok


def report(df):
    print("\n" + "=" * 60)
    print("TIER 1: is S5 the largest gain everywhere, or only at (8,4,6)?")
    print("=" * 60)
    n_cells = df.groupby("subject").size().iloc[0]
    print(f"\ngrid cells per subject: {n_cells}\n")

    print("--- per-subject delta across the WHOLE grid ---")
    g = df.groupby("subject")["delta"].agg(["min", "median", "max"])
    g["max_trials"] = (g["max"] * 216).round().astype(int)
    print(g.round(4).to_string())

    # The decisive question, asked cell by cell rather than on averages.
    print("\n--- in how many cells is S5's delta the largest of all 9 subjects? ---")
    piv = df.pivot_table(index=["k_best", "n_csp_fb", "n_csp_single"],
                         columns="subject", values="delta")
    winner = piv.idxmax(axis=1)
    counts = winner.value_counts()
    for s, c in counts.items():
        print(f"  S{s}: {c}/{len(piv)} cells ({100*c/len(piv):.0f}%)")

    print("\n--- margin: S5's delta minus the best OTHER subject, per cell ---")
    others = piv.drop(columns=[5])
    margin = piv[5] - others.max(axis=1)
    print(f"  min margin  : {margin.min():+.4f}  ({round(margin.min()*216):+d} trials)")
    print(f"  median      : {margin.median():+.4f}  ({round(margin.median()*216):+d} trials)")
    print(f"  cells where S5 is NOT the max: {(margin <= 0).sum()}/{len(margin)}")

    print("\n--- worst case for the paper: S5's smallest gain anywhere ---")
    s5 = df[df.subject == 5].sort_values("delta")
    print(s5[["k_best", "n_csp_fb", "n_csp_single", "kappa_csp",
              "kappa_fbcsp", "delta", "delta_trials"]].head(3).round(4).to_string(index=False))

    print("\n--- best case for S2/S6 anywhere (do they ever look like S5?) ---")
    for s in (2, 6):
        b = df[df.subject == s].sort_values("delta", ascending=False).iloc[0]
        print(f"  S{s}: max delta = {b.delta:+.4f} ({b.delta_trials:+d} trials) "
              f"at k_best={b.k_best}, n_csp_fb={b.n_csp_fb}, n_csp_single={b.n_csp_single}")
    print("\n  (phase3b null_delta_p95 was ~.08-.15. Compare against that: a max")
    print("   delta inside that range is noise, not a rescue.)")

    print("\nwrote phase3c_grid.csv")


# ---------------------------------------------------------------- Tier 2
def one_permutation(perm_idx, Xtr_b, ytr, Xte_b, yte, Xtr_s, Xte_s, cfg):
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)
    Ftr, Fte = fbcsp_features(Xtr_b, ytr_perm, Xte_b, cfg["n_csp_fb"])
    k_fb, _ = select_and_lda(Ftr, ytr_perm, Fte, yte, cfg["k_best"])
    pred_csp = fit_predict_csp(Xtr_s, ytr_perm, Xte_s, cfg["n_csp_single"])
    k_csp = cohen_kappa_score(yte, pred_csp)
    return k_fb, k_csp, k_fb - k_csp


def run_permutation():
    rows = []
    for ai, cfg in enumerate(ALT_SETTINGS):
        print(f"\n########## ALT SETTING {ai}: {cfg} ##########", flush=True)
        for subj in SUBJECTS:
            print(f"\n=== Subject {subj} ===", flush=True)
            Xtr_b, Xte_b, Xtr_s, Xte_s, ytr, yte = load_subject(subj)

            Ftr, Fte = fbcsp_features(Xtr_b, ytr, Xte_b, cfg["n_csp_fb"])
            k_fb_obs, _ = select_and_lda(Ftr, ytr, Fte, yte, cfg["k_best"])
            k_csp_obs = cohen_kappa_score(
                yte, fit_predict_csp(Xtr_s, ytr, Xte_s, cfg["n_csp_single"]))
            d_obs = k_fb_obs - k_csp_obs
            print(f"observed: FBCSP={k_fb_obs:.3f} CSP={k_csp_obs:.3f} "
                  f"delta={d_obs:.3f}", flush=True)

            out = Parallel(n_jobs=N_JOBS)(
                delayed(one_permutation)(i, Xtr_b, ytr, Xte_b, yte,
                                         Xtr_s, Xte_s, cfg)
                for i in tqdm(range(N_PERM), desc=f"alt{ai} S{subj}", ncols=80))
            d_null = np.array([o[2] for o in out])
            p_delta = (np.sum(d_null >= d_obs) + 1) / (N_PERM + 1)

            rows.append(dict(alt=ai, **cfg, subject=subj,
                             kappa_fbcsp=k_fb_obs, kappa_csp=k_csp_obs,
                             delta=d_obs, p_delta=p_delta,
                             n_null_ge_obs=int(np.sum(d_null >= d_obs)),
                             null_delta_max=d_null.max(),
                             null_delta_p95=np.percentile(d_null, 95)))
            print(f"p_delta={p_delta:.4f}  (#null>=obs = {int(np.sum(d_null>=d_obs))})",
                  flush=True)
            np.save(f"permutation_nulls/perm_null_delta_alt{ai}_S{subj}.npy", d_null)

            # Checkpoint after EVERY subject, not at the end. This is a ~4 hour
            # unattended run; if it dies at subject 7 of alt1 the .npy files
            # survive but an end-only CSV write would lose the whole table.
            pd.DataFrame(rows).to_csv("results/phase3c_alt_permutation.csv", index=False)
            print(f"  [checkpoint] {len(rows)}/{len(ALT_SETTINGS)*len(SUBJECTS)} "
                  f"rows written to phase3c_alt_permutation.csv", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("results/phase3c_alt_permutation.csv", index=False)
    print("\n" + df.round(4).to_string(index=False))
    print("\n--- p_delta < .05 at each alt setting (should be S5 and only S5) ---")
    for ai in range(len(ALT_SETTINGS)):
        sig = df[(df.alt == ai) & (df.p_delta < .05)].subject.tolist()
        print(f"  alt{ai} {ALT_SETTINGS[ai]}: significant subjects = {sig}")
    print("\nwrote phase3c_alt_permutation.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--permute", action="store_true",
                    help="Tier 2: full permutation test at ALT_SETTINGS. Hours.")
    args = ap.parse_args()

    banner()
    df = run_grid()
    if not verify_against_phase3b(df):
        sys.exit(1)          # the sweep disagreed with the paper -> stop
    report(df)

    if args.permute:
        run_permutation()
