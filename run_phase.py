#!/usr/bin/env python3
"""
run_phase.py -- run any analysis phase on any registered dataset.

    python run_phase.py --probe   --dataset bnci2015_001 --subjects 1
    python run_phase.py --phase 1 --dataset bnci2015_001
    python run_phase.py --phase 2 --dataset bnci2015_001
    python run_phase.py --phase 3 --dataset bnci2015_001
    python run_phase.py --phase 3b --dataset bnci2015_001
    python run_phase.py --phase 3g --dataset bnci2015_001

RELATIONSHIP TO THE ORIGINAL SCRIPTS
------------------------------------
phase1_baseline.py, phase2_separability.py, phase3_stronger_methods.py and
phase3b_permutation.py stay exactly where they are and still produce the submitted 2a
numbers. This driver reproduces their ANALYSIS through bci_pipeline.py so it can be
pointed at other datasets. It deliberately does NOT reproduce their FIGURE code: the
figures hardcode 2a's failing subjects (S2/S5/S6), 2a's label offsets and 2a's ellipse,
and a figure that silently relabels itself for a different dataset is worse than no
figure. Cross-dataset figures are a separate job, done once the numbers exist.

VERIFY BEFORE YOU TRUST
-----------------------
Run `verify_refactor.py` first. It re-runs phases 1 and 2 on 2a through this code and
compares against results/phase1_results.csv and results/phase2_separability.csv at full
float precision. If that does not pass, nothing this script prints about any other
dataset means anything.

--probe is the second gate: it loads one subject and checks the registry's claims about
sessions, classes, channels, sampling rate and trial counts against the actual recording.
All three datasets are now verified=True, each by an actual probe run rather than by
assertion (2a from the original analysis, BNCI2015-001 on 2026-07-30 subjects 1 and 8,
Lee2019 on 2026-07-30 subjects 1 and 2). Probe again after any MOABB upgrade: two of the
three needed a workaround for MOABB behaviour that changed nothing visible until it was
checked -- a session-selection bug and a stim-versus-annotation marker convention.
"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

# Must be set BEFORE mne is imported. Joblib workers re-execute this module's top level in
# fresh processes, so this line runs in every worker too.
os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                  # noqa: E402
import bci_pipeline as P                                             # noqa: E402

# Transfer gate (Step 2). Single source for this file; audit_manuscript.py keeps its own
# independent copy on purpose (an auditor must not import the constants it audits).
GATE_WITHIN = 0.20
GATE_CROSS = 0.10
# Kappas are compared after rounding to GATE_ROUND decimals (2026-11-30). Lee2019 S10's
# cross-session kappa is exactly 0.10 (55/100 correct) but is stored as 0.0999999999999999,
# which passed the raw "< 0.10". The rule as written is "< .10", so S10 is NOT a gate subject.
GATE_ROUND = 9


def _gate_mask(df, within_col="cv_kappa_csp", cross_col="cross_kappa_csp"):
    """Step-2 transfer gate on a phase-3g-style table, compared after rounding."""
    return ((df[within_col].round(GATE_ROUND) > GATE_WITHIN) &
            (df[cross_col].round(GATE_ROUND) < GATE_CROSS))
# Phase 3j calibration block: first K_CAL test trials per class (fixed for all cohorts).
K_CAL = 10
# Phase 3k (BNCI S8-S11 only): size-matched A+B training subsample, drawn N times.
N_SUBSAMPLE_DRAWS = 20
SUBSAMPLE_PER_CLASS = 50


def _dataset(spec):
    import moabb.datasets
    return getattr(moabb.datasets, spec.moabb_class)()


def _prepare(spec, subj, ds, bands=False):
    """
    Load one subject and return everything the phases need.
    Returns dict with raw_tr, raw_te, unused sessions, and the label report.
    """
    import mne
    mne.set_log_level("ERROR")
    data = P.load_subject(spec, subj, ds)
    k_tr, k_te, unused = P.session_keys(data, spec)
    raw_tr = P.load_raw_session(data[k_tr])
    raw_te = P.load_raw_session(data[k_te])
    out = dict(raw_tr=raw_tr, raw_te=raw_te, k_tr=k_tr, k_te=k_te, unused=unused)
    if unused:
        print(f"  [session policy] subject {subj}: train={k_tr} test={k_te} "
              f"UNUSED={unused}  (deliberate; see bci_datasets.py)", flush=True)
    return out


# ---------------------------------------------------------------------------
# --probe
# ---------------------------------------------------------------------------
def probe(spec, subjects):
    import mne
    ds = _dataset(spec)
    print(f"\nPROBING {spec.key} ({spec.label})")
    print(f"registry says: {spec.n_subjects} subjects, {spec.n_classes} classes "
          f"{list(spec.class_names)}, {spec.n_channels} ch, {spec.sfreq:.0f} Hz, "
          f"{spec.trials_per_class_per_session} trials/class/session")
    if spec.known_issues:
        print("open questions in the registry:")
        for i, s in enumerate(spec.known_issues, 1):
            print(f"  {i}. {s}")
    print()

    mismatches, unverified = [], []
    for subj in subjects:
        data = P.load_subject(spec, subj, ds)
        keys = sorted(data.keys())
        k_tr, k_te, unused = P.session_keys(data, spec)
        raw_tr = P.load_raw_session(data[k_tr])

        ann = sorted(set(raw_tr.annotations.description))
        sf = raw_tr.info["sfreq"]
        # EEG only: a stim channel is carried through load_raw_session for datasets that
        # have no annotations, and it must not be counted against the registry.
        nch = len(mne.pick_types(raw_tr.info, eeg=True))

        _, src = P.raw_events(raw_tr)
        Xtr, ytr = P.epoch_band(raw_tr, P.FMIN, P.FMAX)
        classes, counts = np.unique(ytr, return_counts=True)

        # For the stim path the integer codes come from MOABB's own event_id, not from
        # an alphabetical sort of annotation descriptions, so print the mapping instead
        # of assuming it. A swapped mapping does not change kappa, but it does silently
        # relabel every class name in the figures and the text.
        ev_id = getattr(ds, "event_id", None) or {}
        by_code = ", ".join(f"{v}={k}" for k, v in sorted(ev_id.items(), key=lambda x: x[1]))

        print(f"subject {subj}: sessions={keys} (train={k_tr}, test={k_te}"
              f"{', unused=' + str(unused) if unused else ''})")
        print(f"   sfreq {sf:.0f} Hz | {nch} EEG ch | markers from {src.upper()}"
              f" | annotations {ann}")
        if src == "stim":
            print(f"   dataset event_id: {by_code or '(dataset exposes none)'}")
        print(f"   epoch codes {classes.tolist()} counts {counts.tolist()} "
              f"| X {Xtr.shape} after resample to {P.RESAMPLE_HZ}")

        if abs(sf - spec.sfreq) > 1e-6:
            mismatches.append(f"S{subj} sfreq {sf} != registry {spec.sfreq}")
        if nch != spec.n_channels:
            mismatches.append(f"S{subj} channels {nch} != registry {spec.n_channels}")
        if len(classes) != spec.n_classes:
            mismatches.append(f"S{subj} classes {len(classes)} != registry {spec.n_classes}")
        if src == "annotations":
            if tuple(ann) != tuple(spec.class_names):
                mismatches.append(f"S{subj} annotations {ann} != registry "
                                  f"{list(spec.class_names)} -- THE INTEGER CODES DEPEND "
                                  f"ON THIS ALPHABETICAL ORDER")
        elif ev_id:
            in_code_order = tuple(k for k, _ in sorted(ev_id.items(), key=lambda x: x[1]))
            if in_code_order != tuple(spec.class_names):
                mismatches.append(
                    f"S{subj} event_id in code order {list(in_code_order)} != registry "
                    f"{list(spec.class_names)} -- class NAMES in every figure and table "
                    f"come from this order; kappa is unaffected, the labels are not")
        else:
            unverified.append(
                f"S{subj} markers came from a stim channel and the dataset exposes no "
                f"event_id, so which integer means which class is UNVERIFIED here. It "
                f"does not affect kappa or the separability index. Confirm against the "
                f"dataset paper before writing class names into a figure.")
        tpc = spec.trials_per_class_per_session
        if tpc is not None and not all(c == tpc for c in counts):
            mismatches.append(f"S{subj} trials/class {counts.tolist()} != registry {tpc} "
                              f"-> ratio is {min(counts)/nch:.2f}, not "
                              f"{spec.trials_per_channel:.2f}")
        print()

    print("=" * 70)
    if unverified:
        print("COULD NOT VERIFY (not a failure, but do not forget it):")
        for m in unverified:
            print(f"  {m}")
        print()
    if mismatches:
        print("REGISTRY DISAGREES WITH THE DATA -- fix bci_datasets.py before running:")
        for m in mismatches:
            print(f"  {m}")
        return 1
    print("registry matches the data on every checked field.")
    print("Set verified=True for this dataset in bci_datasets.py.")
    return 0


# ---------------------------------------------------------------------------
# phase 1
# ---------------------------------------------------------------------------
def phase1(spec, subjects, out_dir):
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    ds = _dataset(spec)
    rows = []
    for subj in subjects:
        d = _prepare(spec, subj, ds)
        Xtr, ytr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte, yte = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        rep = P.check_labels(ytr, yte, spec)
        pred = P.fit_predict_csp(Xtr, ytr, Xte)
        acc = accuracy_score(yte, pred)
        kappa = cohen_kappa_score(yte, pred)
        rows.append(dict(subject=subj, accuracy=acc, kappa=kappa,
                         n_train=rep["n_train"], n_test=rep["n_test"]))
        print(f"Subject {subj}: acc={acc:.3f}  kappa={kappa:.3f}  "
              f"(train n={rep['n_train']}, test n={rep['n_test']}, "
              f"balanced={rep['balanced']})", flush=True)
    df = pd.DataFrame(rows)
    path = Path(out_dir) / "phase1_results.csv"
    df.to_csv(path, index=False)
    print(f"\nwrote {path}")
    print(df.round(3).to_string(index=False))
    print(f"\nmean kappa {df['kappa'].mean():.3f}")
    return df


# ---------------------------------------------------------------------------
# phase 2
# ---------------------------------------------------------------------------
def phase2(spec, subjects, out_dir):
    from pyriemann.estimation import Covariances
    ds = _dataset(spec)
    rows, var_rows = [], []
    for subj in subjects:
        d = _prepare(spec, subj, ds)
        X, y = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)      # TRAIN session only
        covs = Covariances(estimator=P.COV_ESTIMATOR).transform(X)
        ratio, between, within = P.separability_ratio(covs, y)
        cent, b_c, w_c = P.separability_ratio_centroid(covs, y)
        rows.append(dict(subject=subj, sep_ratio=ratio, between=between, within=within))
        var_rows.append(dict(subject=subj, sep_pairwise=ratio, sep_centroid=cent,
                             between_pairwise=between, within_pairwise=within,
                             between_centroid=b_c, within_centroid=w_c))
        print(f"Subject {subj}: separability={ratio:.3f}  "
              f"(between={between:.3f}, within={within:.3f})", flush=True)

    sep_df = pd.DataFrame(rows)
    p1 = Path(out_dir) / "phase1_results.csv"
    if not p1.exists():
        raise SystemExit(f"{p1} not found. Run --phase 1 for this dataset first.")
    k = pd.read_csv(p1)
    k = k[k["subject"].notna()].drop_duplicates(subset="subject").copy()
    k["subject"] = k["subject"].astype(int)
    merged = sep_df.merge(k[["subject", "kappa", "accuracy"]], on="subject")
    path = Path(out_dir) / "phase2_separability.csv"
    merged.to_csv(path, index=False)

    # The two classDis forms, side by side, as a PRODUCT OF THE PIPELINE rather than of a
    # hand-run script -- audit_manuscript.py's variant anchor reads this file and HARD
    # FAILS when it is absent, because a missing input means phase 2 was not run to
    # completion. For two classes Eq. (7) = Eq. (6)/2 exactly; assert it rather than
    # trusting it, since a silent divergence there would mean one estimator is wrong.
    var_df = pd.DataFrame(var_rows).merge(k[["subject", "kappa", "accuracy"]], on="subject")
    if spec.n_classes == 2:
        err = float(np.abs(var_df["sep_centroid"] * 2 - var_df["sep_pairwise"]).max())
        if err > 1e-9:
            raise SystemExit(
                f"FAIL: on a 2-class dataset the two classDis forms must be exactly "
                f"proportional (Eq. 7 = Eq. 6 / 2); max deviation {err:.3e}. One of the "
                f"two estimators is wrong. Do not use either number until this is fixed.")
        print(f"2-class identity check: max |2*centroid - pairwise| = {err:.3e}  PASS")
    var_path = Path(out_dir) / "phase2_classdis_variants.csv"
    var_df.to_csv(var_path, index=False)
    print(f"wrote {var_path}")
    r_p, _ = _pearson(var_df["sep_pairwise"].to_numpy(), var_df["kappa"].to_numpy())
    r_c, _ = _pearson(var_df["sep_centroid"].to_numpy(), var_df["kappa"].to_numpy())
    print(f"classDis variants: r_pairwise = {r_p:.4f}, r_centroid = {r_c:.4f}, "
          f"|delta r| = {abs(r_p - r_c):.4f}")
    print(f"\nwrote {path}")
    print(merged.round(3).to_string(index=False))

    r, p = _pearson(merged["sep_ratio"].to_numpy(), merged["kappa"].to_numpy())
    lo, hi = _fisher_ci(r, len(merged))
    print(f"\nPearson r (separability vs kappa) = {r:.4f}, p = {p:.5f}, n = {len(merged)}")
    print(f"95% CI (Fisher z)                = [{lo:.3f}, {hi:.3f}]  width {hi-lo:.3f}")
    print("Report the interval. On 2a (n=9) it is [.55, .98], whose lower bound is "
          "essentially Blankertz et al. (2010)'s point estimate of .53.")
    return merged


def _pearson(x, y):
    from scipy.stats import pearsonr
    res = pearsonr(x, y)
    return float(res[0]), float(res[1])


def _fisher_ci(r, n, alpha=0.05):
    import math
    if n < 4:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    from scipy.stats import norm
    crit = norm.ppf(1 - alpha / 2)
    return math.tanh(z - crit * se), math.tanh(z + crit * se)


# ---------------------------------------------------------------------------
# phase 3
# ---------------------------------------------------------------------------
def phase3(spec, subjects, out_dir):
    from sklearn.metrics import cohen_kappa_score, accuracy_score, make_scorer
    from sklearn.model_selection import permutation_test_score, StratifiedKFold
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM

    kappa_scorer = make_scorer(cohen_kappa_score)
    ds = _dataset(spec)
    rows = []
    for subj in subjects:
        d = _prepare(spec, subj, ds)
        raw_tr, raw_te = d["raw_tr"], d["raw_te"]

        Xtr_bands, Xte_bands, ytr, yte = _band_stacks(raw_tr, raw_te)
        pred_fb = P.fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands)
        kappa_fb = cohen_kappa_score(yte, pred_fb)
        acc_fb = accuracy_score(yte, pred_fb)

        Xtr_b, ytr_b = P.epoch_band(raw_tr, P.FMIN, P.FMAX)
        Xte_b, yte_b = P.epoch_band(raw_te, P.FMIN, P.FMAX)
        Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr_b)
        Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte_b)
        mdm = MDM().fit(Ctr, ytr_b)
        pred_mdm = mdm.predict(Cte)
        kappa_mdm = cohen_kappa_score(yte_b, pred_mdm)
        acc_mdm = accuracy_score(yte_b, pred_mdm)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        _, _, pval_mdm = permutation_test_score(
            MDM(), Ctr, ytr_b, scoring=kappa_scorer, cv=cv,
            n_permutations=P.N_PERM, random_state=0, n_jobs=-1)

        rows.append(dict(subject=subj, kappa_fbcsp=kappa_fb, acc_fbcsp=acc_fb,
                         kappa_mdm=kappa_mdm, acc_mdm=acc_mdm, mdm_perm_p=pval_mdm))
        print(f"S{subj}: FBCSP k={kappa_fb:.3f} | MDM k={kappa_mdm:.3f} "
              f"| MDM perm p={pval_mdm:.3f}", flush=True)

    phase3_df = pd.DataFrame(rows)
    p1 = pd.read_csv(Path(out_dir) / "phase1_results.csv")
    p1 = p1[p1["subject"].notna()].drop_duplicates(subset="subject").copy()
    p1["subject"] = p1["subject"].astype(int)
    p1 = p1.rename(columns={"kappa": "kappa_csp"})
    tbl = p1[["subject", "kappa_csp"]].merge(phase3_df, on="subject")
    tbl = tbl[["subject", "kappa_csp", "kappa_fbcsp", "kappa_mdm", "mdm_perm_p"]]
    path = Path(out_dir) / "phase3_comparison.csv"
    tbl.to_csv(path, index=False)
    print(f"\nwrote {path}")
    print(tbl.round(3).to_string(index=False))
    return tbl


def _band_stacks(raw_tr, raw_te):
    """Precompute per-band epochs once. Filtering is label-independent."""
    Xtr_bands, Xte_bands, ytr, yte = [], [], None, None
    for (lo, hi) in P.BANDS:
        Xtr_b, ytr_b = P.epoch_band(raw_tr, lo, hi)
        Xte_b, yte_b = P.epoch_band(raw_te, lo, hi)
        Xtr_bands.append(Xtr_b)
        Xte_bands.append(Xte_b)
        if ytr is None:
            ytr, yte = ytr_b, yte_b
    return Xtr_bands, Xte_bands, ytr, yte


# ---------------------------------------------------------------------------
# phase 3b
# ---------------------------------------------------------------------------
def phase3b(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    """
    Paired permutation test on delta-kappa, RESUMABLE.

    WHY RESUMABLE
    -------------
    On 2a this is 9 subjects and on BNCI2015-001 it is 12 at ~3 minutes each. On
    Lee2019_MI it is 54 subjects at 62 channels, where the per-permutation cost rises
    roughly 11-23x, i.e. a run measured in DAYS rather than minutes. A multi-day run with
    no resume means one closed lid, one kernel panic or one accidental Ctrl-C throws away
    everything, and there is no honest way to salvage half of it.

    So a subject is skipped when its archived null already exists at the right length AND
    its row is already in the output CSV. Both conditions, because a null without a row
    means the run died between np.save and the DataFrame write, and a row without a null
    means the archive is incomplete. Either one alone is a broken state that must re-run.

    This makes `--subjects 1-10`, then `11-20`, then the rest, produce exactly the same
    CSV as one uninterrupted run: the RNG is seeded per permutation index
    (SEED + perm_idx), not per run, so the null for subject k is identical however the
    work was split.

    Use --force to recompute a subject that already has archived results.
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "phase3b_permutation.csv"

    done = {}
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path).set_index("subject")
        for s_ in prev.index:
            f = Path(nulls_dir) / f"perm_null_delta_S{s_}.npy"
            if f.exists() and len(np.load(f, mmap_mode="r")) == n_perm:
                done[int(s_)] = prev.loc[s_].to_dict()
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: "
              f"{sorted(done)}", flush=True)
        print(f"[resume] {len(todo)} to run: {todo}", flush=True)
        if not todo:
            print("[resume] nothing to do. Pass --force to recompute.", flush=True)
    ds = _dataset(spec)
    rows = [dict(subject=k, **v) for k, v in sorted(done.items())]
    for subj in todo:
        print(f"\n=== Subject {subj} ({todo.index(subj)+1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        Xtr_bands, Xte_bands, ytr, yte = _band_stacks(d["raw_tr"], d["raw_te"])
        Xtr_single, _ = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte_single, _ = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        P.check_labels(ytr, yte, spec)

        pred_fb = P.fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands)
        pred_csp = P.fit_predict_csp(Xtr_single, ytr, Xte_single)
        k_fb_obs = cohen_kappa_score(yte, pred_fb)
        k_csp_obs = cohen_kappa_score(yte, pred_csp)
        d_obs = k_fb_obs - k_csp_obs
        print(f"observed: FBCSP={k_fb_obs:.3f} CSP={k_csp_obs:.3f} delta={d_obs:.3f}",
              flush=True)

        out = Parallel(n_jobs=n_jobs)(
            delayed(P.one_permutation)(i, Xtr_bands, ytr, Xte_bands, yte,
                                       Xtr_single, Xte_single)
            for i in tqdm(range(n_perm), desc=f"S{subj} perms", ncols=80))
        k_fb_null = np.array([o[0] for o in out])
        k_csp_null = np.array([o[1] for o in out])
        d_null = np.array([o[2] for o in out])

        rows.append(dict(
            subject=subj, kappa_fbcsp=k_fb_obs, kappa_csp=k_csp_obs, delta=d_obs,
            p_fbcsp=P.perm_pvalue(k_fb_null, k_fb_obs, n_perm),
            p_csp=P.perm_pvalue(k_csp_null, k_csp_obs, n_perm),
            p_delta=P.perm_pvalue(d_null, d_obs, n_perm),
            null_delta_mean=d_null.mean(),
            null_delta_p95=np.percentile(d_null, 95)))
        np.save(Path(nulls_dir) / f"perm_null_delta_S{subj}.npy", d_null)
        el = time.time() - t0
        remaining = len(todo) - todo.index(subj) - 1
        print(f"p_delta={rows[-1]['p_delta']:.4f}   [{el/60:.1f} min for this subject; "
              f"{remaining} left -> ~{el*remaining/3600:.1f} h remaining]", flush=True)
        # Write the CSV after EVERY subject, not at the end. A run killed at subject 40
        # of 54 must leave 39 usable rows behind, not an empty file.
        pd.DataFrame(rows).sort_values("subject").to_csv(csv_path, index=False)

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    path = csv_path
    print(f"\nwrote {path}")
    print(df.round(4).to_string(index=False))
    a = P.bonferroni_alpha(len(subjects))
    sig = df[df["p_delta"] < a]
    print(f"\nBonferroni alpha = .05/{len(subjects)} = {a:.5f}")
    print(f"subjects surviving: {sig['subject'].tolist() or 'none'}")
    print("Reminder: p = 1/1001 = .000999 is this test's FLOOR. Report p < .001.")
    return df



# ---------------------------------------------------------------------------
# phase 3g -- is a "neural failure" actually a failure to TRANSFER?
# ---------------------------------------------------------------------------
def phase3h(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    """
    Cross-session MDM permutation test. RESUMABLE.

    WHAT IT IS FOR
    --------------
    Step 3's recovery criterion asks whether a stronger decoder gets a gate-flagged
    subject across the session boundary. For FBCSP that test already exists: phase 3b's
    `p_fbcsp` permutes the training labels, refits FBCSP, and scores the intact test
    session. For MDM there was NO cross-session test anywhere in the pipeline --
    phase 3's `mdm_perm_p` is a within-session 5-fold CV test, printed next to a
    cross-session kappa. See bci_pipeline.one_permutation_mdm for the full note.

    WHY IT IS A SEPARATE PHASE AND NOT A THIRD RETURN VALUE FROM one_permutation
    ---------------------------------------------------------------------------
    Adding MDM to one_permutation would change nothing about the FBCSP and CSP nulls
    mathematically, but it would change the archived .npy files for 2a and BNCI2015-001
    and break `verify_refactor.py`'s bit-identity check against the submitted analysis.
    A new phase writing its own files leaves every existing archive untouched.

    SELF-CHECK
    ----------
    The observed MDM kappa recomputed here must equal the one phase 3 already wrote to
    phase3_comparison.csv. If it does not, the two scripts disagree about preprocessing,
    and the p-value would be describing different data from the kappa it is attached to.
    That is the exact failure this phase exists because of, so it aborts rather than
    warns.
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    p3f = Path(out_dir) / "phase3_comparison.csv"
    if not p3f.exists():
        raise SystemExit(
            f"FAIL: {p3f} not found. This phase self-checks its observed kappa against "
            f"phase 3's, so phase 3 must run first:\n"
            f"    python run_phase.py --phase 3 --dataset {spec.key}\n"
            f"Checked before any subject is processed, so nothing has been wasted.")
    ref = pd.read_csv(p3f).set_index("subject")["kappa_mdm"]

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "phase3h_mdm_permutation.csv"

    done = {}
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path).set_index("subject")
        for s_ in prev.index:
            f = Path(nulls_dir) / f"perm_null_mdm_S{s_}.npy"
            if f.exists() and len(np.load(f, mmap_mode="r")) == n_perm:
                done[int(s_)] = prev.loc[s_].to_dict()
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
        print(f"[resume] {len(todo)} to run: {todo}", flush=True)
        if not todo:
            print("[resume] nothing to do. Pass --force to recompute.", flush=True)

    ds = _dataset(spec)
    rows = [dict(subject=k, **v) for k, v in sorted(done.items())]
    for subj in todo:
        print(f"\n=== Subject {subj} ({todo.index(subj)+1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        # Mirrors phase3 exactly: same band, same estimator, same order.
        Xtr_b, ytr_b = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte_b, yte_b = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        P.check_labels(ytr_b, yte_b, spec)
        Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr_b)
        Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte_b)

        k_obs = cohen_kappa_score(yte_b, MDM().fit(Ctr, ytr_b).predict(Cte))
        if subj in ref.index:
            drift = abs(k_obs - float(ref.loc[subj]))
            if drift > 1e-9:
                raise SystemExit(
                    f"SELF-CHECK FAILED for S{subj}: this phase computes MDM kappa "
                    f"{k_obs:.10f}, phase3_comparison.csv says {float(ref.loc[subj]):.10f} "
                    f"(difference {drift:.2e}). The two scripts disagree about "
                    f"preprocessing. Do not use these p-values -- they would describe "
                    f"different data from the kappa they are attached to.")
        else:
            print(f"  [warn] S{subj} is not in phase3_comparison.csv; observed kappa "
                  f"cannot be cross-checked.", flush=True)

        null = np.array(Parallel(n_jobs=n_jobs)(
            delayed(P.one_permutation_mdm)(i, Ctr, ytr_b, Cte, yte_b)
            for i in tqdm(range(n_perm), desc=f"S{subj} MDM perms", ncols=80)))
        p = P.perm_pvalue(null, k_obs, n_perm)

        rows.append(dict(subject=subj, kappa_mdm=k_obs, p_mdm=p,
                         null_mdm_mean=float(null.mean()),
                         null_mdm_p95=float(np.percentile(null, 95)),
                         above_chance=bool(k_obs > 0)))
        np.save(Path(nulls_dir) / f"perm_null_mdm_S{subj}.npy", null)
        el = time.time() - t0
        remaining = len(todo) - todo.index(subj) - 1
        flag = "" if k_obs > 0 else "   [observed kappa <= 0: a small p here is NOT recovery]"
        print(f"kappa={k_obs:.3f}  p_mdm={p:.4f}  null mean={null.mean():+.3f}{flag}\n"
              f"[{el/60:.1f} min for this subject; {remaining} left "
              f"-> ~{el*remaining/3600:.1f} h remaining]", flush=True)
        pd.DataFrame(rows).sort_values("subject").to_csv(csv_path, index=False)

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}")
    print(df.round(4).to_string(index=False))

    floor = 1.0 / (n_perm + 1)
    a_full = P.bonferroni_alpha(len(subjects))
    print(f"\nsmallest attainable p with {n_perm} permutations = 1/{n_perm+1} = {floor:.6f}")
    verdict = ("reachable" if floor < a_full else
               "*** UNREACHABLE: no subject can be significant at this correction ***")
    print(f"full-cohort Bonferroni alpha = .05/{len(subjects)} = {a_full:.6f}   -> {verdict}")
    print("\nThe gate-passing subset and its Bonferroni threshold are an INTERPRETATION "
          "and are deliberately not applied here. This file reports p_mdm per subject; "
          "which family it is corrected within is a decision recorded in the manuscript, "
          "not a constant baked into the script.")
    sig_note = df[df["above_chance"] & (df["p_mdm"] < a_full)]["subject"].tolist()
    print(f"subjects with kappa > 0 AND p < full-cohort alpha: {sig_note or 'none'}")
    return df


def phase3i(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.base import invsqrtm
    import warnings
    try:
        from pyriemann.utils.base import powm
    except ImportError:
        from scipy.linalg import fractional_matrix_power as powm
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    p3f = Path(out_dir) / "phase3_comparison.csv"
    p3gf = Path(out_dir) / "phase3g_within_session.csv"
    for f, phase in ((p3f, "3"), (p3gf, "3g")):
        if not f.exists():
            raise SystemExit(
                f"FAIL: {f} not found. Phase 3i needs phase {phase} first:\n"
                f"    python run_phase.py --phase {phase} --dataset {spec.key}\n"
                f"Checked before any subject is processed.")
    ref_plain = pd.read_csv(p3f).set_index("subject")["kappa_mdm"]
    p3g = pd.read_csv(p3gf)
    gate_mask = _gate_mask(p3g)
    gate_subjects = p3g.loc[gate_mask, "subject"].tolist()
    alpha_gate = P.bonferroni_alpha(len(gate_subjects)) if gate_subjects else float("nan")
    print(f"gate-passing subjects (from phase 3g): {gate_subjects}")
    if gate_subjects:
        print(f"  Bonferroni alpha for gate set = .05/{len(gate_subjects)} = {alpha_gate:.5f}")

    def recenter(C):
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            M = mean_riemann(C)
            conv_msgs = [
                str(x.message) for x in w_list
                if issubclass(x.category, UserWarning) and "Convergence" in str(x.message)
            ]
            if conv_msgs:
                raise SystemExit(
                    f"recenter() failed: mean_riemann did not converge: "
                    f"{'; '.join(conv_msgs)}"
                )
        M_inv_sqrt = invsqrtm(M)
        return M_inv_sqrt @ C @ M_inv_sqrt

    ds = _dataset(spec)
    first_subj = subjects[0]
    print(f"\n=== self-checks (subject {first_subj}) ===")
    d = _prepare(spec, first_subj, ds)
    Xtr, ytr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
    Xte, yte = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
    Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr)
    Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte)
    Ctr_rc = recenter(Ctr)
    Cte_rc = recenter(Cte)

    for name, C_rc in (("train", Ctr_rc), ("test", Cte_rc)):
        M = mean_riemann(C_rc)
        err = np.linalg.norm(M - np.eye(M.shape[0]), 'fro')
        print(f"  A[{name}]. ||mean_riemann(recentered) - I||_F = {err:.2e}  "
              f"{'PASS' if err < 1e-6 else 'FAIL'}")
        if err >= 1e-6:
            raise SystemExit(f"Check A[{name}] failed. Recentering direction or mean is wrong.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred_orig = cross_val_predict(MDM(), Ctr, ytr, cv=cv)
    pred_rc = cross_val_predict(MDM(), Ctr_rc, ytr, cv=cv)
    n_diff = int((pred_orig != pred_rc).sum())
    print(f"  B. within-session CV: {n_diff}/{len(ytr)} predictions differ  "
          f"{'PASS' if n_diff == 0 else 'FAIL'}")
    if n_diff != 0:
        raise SystemExit(f"Check B failed: {n_diff} predictions differ. Recentering implementation is broken.")

    print(f"  Exact sub-check (first_subj={first_subj}):")
    M_first = mean_riemann(Ctr)
    for t in (0.5, 0.25, -0.5):
        A_t = powm(M_first, t)
        Ctr_t = A_t @ Ctr @ A_t.T
        Ctr_t_rc = recenter(Ctr_t)
        err = np.linalg.norm(Ctr_t_rc - Ctr_rc)  # whole stack, flattened; 'fro' rejects 3-D
        norm = np.linalg.norm(Ctr_rc)
        rel = err / norm if norm > 0 else err
        print(f"     t={t:+.2f}: rel err = {rel:.2e}  {'PASS' if rel < 1e-8 else 'FAIL'}")
        if rel >= 1e-8:
            raise SystemExit(f"Exact sub-check failed at t={t}.")

    if spec.key == "bnci2015_001" and 11 in subjects:
        print(f"  C. positive control on S11:")
        d11 = _prepare(spec, 11, ds)
        X11, y11 = P.epoch_band(d11["raw_tr"], P.FMIN, P.FMAX)
        C11 = Covariances(estimator=P.COV_ESTIMATOR).transform(X11)
        n = len(y11)
        half = n // 2
        C_train, y_train = C11[:half], y11[:half]
        C_test, y_test = C11[half:], y11[half:]
        rng = np.random.default_rng(42)
        n_ch = C11.shape[1]
        A = rng.standard_normal((n_ch, n_ch)) / np.sqrt(n_ch)
        A = A @ A.T + 0.5 * np.eye(n_ch)
        C_test_t = A @ C_test @ A.T
        k_ref = cohen_kappa_score(y_test, MDM().fit(C_train, y_train).predict(C_test))
        k_plain = cohen_kappa_score(y_test, MDM().fit(C_train, y_train).predict(C_test_t))
        C_train_rc = recenter(C_train)
        C_test_rc = recenter(C_test_t)
        k_rc = cohen_kappa_score(y_test, MDM().fit(C_train_rc, y_train).predict(C_test_rc))
        print(f"     k_ref (no transform)       = {k_ref:.3f}")
        print(f"     k_plain (after transform)  = {k_plain:.3f}")
        print(f"     k_recentered               = {k_rc:.3f}")
        if k_ref - k_plain <= 0.2:
            raise SystemExit(
                f"Check C uninformative: plain MDM dropped only {k_ref - k_plain:.3f} "
                f"(need >0.2). Increase random SPD transform strength and re-run."
            )
        ok_C = (k_rc >= k_ref - 0.1)
        print(f"     {'PASS' if ok_C else 'FAIL'}  (need k_rc >= k_ref - 0.1)")
        if not ok_C:
            raise SystemExit("Check C failed: pipeline cannot detect recovery.")
    else:
        print(f"  C. skipped (only runs on bnci2015_001 with subject 11)")

    print("=== all self-checks passed ===\n")

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "phase3i_recentered_mdm.csv"

    done = {}
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path).set_index("subject")
        for s_ in prev.index:
            f = Path(nulls_dir) / f"perm_null_mdm_rc_S{s_}.npy"
            if f.exists() and len(np.load(f, mmap_mode="r")) == n_perm:
                done[int(s_)] = prev.loc[s_].to_dict()
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
        print(f"[resume] {len(todo)} to run: {todo}", flush=True)
        if not todo:
            print("[resume] nothing to do. Pass --force to recompute.", flush=True)

    rows = [dict(subject=k, **v) for k, v in sorted(done.items())]
    for subj in todo:
        print(f"\n=== Subject {subj} ({todo.index(subj)+1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        Xtr_b, ytr_b = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte_b, yte_b = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        P.check_labels(ytr_b, yte_b, spec)
        Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr_b)
        Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte_b)
        Ctr_rc = recenter(Ctr)
        Cte_rc = recenter(Cte)

        for name, C_rc in (("train", Ctr_rc), ("test", Cte_rc)):
            M = mean_riemann(C_rc)
            err = np.linalg.norm(M - np.eye(M.shape[0]), 'fro')
            if err >= 1e-6:
                raise SystemExit(f"Check A[{name}] failed for S{subj}: ||M-I||_F = {err:.2e}")

        k_plain_recomputed = cohen_kappa_score(yte_b, MDM().fit(Ctr, ytr_b).predict(Cte))
        if subj in ref_plain.index:
            drift = abs(k_plain_recomputed - float(ref_plain.loc[subj]))
            if drift > 1e-9:
                raise SystemExit(
                    f"SELF-CHECK FAILED for S{subj}: plain MDM kappa {k_plain_recomputed:.10f} "
                    f"!= phase3_comparison {float(ref_plain.loc[subj]):.10f} (drift {drift:.2e})")
        else:
            print(f"  [warn] S{subj} not in phase3_comparison.csv; plain kappa not cross-checked.", flush=True)

        k_obs = cohen_kappa_score(yte_b, MDM().fit(Ctr_rc, ytr_b).predict(Cte_rc))
        k_plain = k_plain_recomputed

        null = np.array(Parallel(n_jobs=n_jobs)(
            delayed(P.one_permutation_mdm)(i, Ctr_rc, ytr_b, Cte_rc, yte_b)
            for i in tqdm(range(n_perm), desc=f"S{subj} MDM-rc perms", ncols=80)))
        p = P.perm_pvalue(null, k_obs, n_perm)

        rows.append(dict(
            subject=subj,
            kappa_mdm_plain=k_plain,
            kappa_mdm_rc=k_obs,
            delta_kappa=k_obs - k_plain,
            p_mdm_rc=p,
            null_mdm_rc_mean=float(null.mean()),
            null_mdm_rc_p95=float(np.percentile(null, 95)),
            above_chance=bool(k_obs > 0),
        ))
        np.save(Path(nulls_dir) / f"perm_null_mdm_rc_S{subj}.npy", null)
        el = time.time() - t0
        remaining = len(todo) - todo.index(subj) - 1
        flag = "" if k_obs > 0 else "   [observed kappa <= 0: a small p here is NOT recovery]"
        print(f"k_plain={k_plain:.3f}  k_rc={k_obs:.3f}  p_rc={p:.4f}  "
              f"null mean={null.mean():+.3f}{flag}\n"
              f"[{el/60:.1f} min for this subject; {remaining} left "
              f"-> ~{el*remaining/3600:.1f} h remaining]", flush=True)
        pd.DataFrame(rows).sort_values("subject").to_csv(csv_path, index=False)

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}")
    print(df.round(4).to_string(index=False))

    floor = 1.0 / (n_perm + 1)
    a_full = P.bonferroni_alpha(len(subjects))
    print(f"\nsmallest attainable p with {n_perm} permutations = 1/{n_perm+1} = {floor:.6f}")
    print(f"full-cohort Bonferroni alpha = .05/{len(subjects)} = {a_full:.6f}")
    if gate_subjects:
        print(f"gate-set Bonferroni alpha = .05/{len(gate_subjects)} = {alpha_gate:.5f}")
        gate_df = df[df["subject"].isin(gate_subjects)]
        sig_gate = gate_df[(gate_df["above_chance"]) &
                           (gate_df["p_mdm_rc"] < alpha_gate)]["subject"].tolist()
        print(f"gate-set subjects with k_rc > 0 and p_rc < {alpha_gate:.5f}: "
              f"{sig_gate or 'none'}")

    print("\nNOTE: the test-session mean M is estimated from ALL test trials "
          "(no labels, but all trials). This is transductive and must be stated "
          "in the manuscript. A causal variant would use only the first k test trials.")
    return df


def phase3j(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False, k_cal=K_CAL):
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.base import invsqrtm, powm, logm
    from pyriemann.transfer import encode_domains, TLRotate
    import warnings
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    p3f = Path(out_dir) / "phase3_comparison.csv"
    p3gf = Path(out_dir) / "phase3g_within_session.csv"
    for f, phase in ((p3f, "3"), (p3gf, "3g")):
        if not f.exists():
            raise SystemExit(
                f"FAIL: {f} not found. Phase 3j needs phase {phase} first:\n"
                f"    python run_phase.py --phase {phase} --dataset {spec.key}\n"
                f"Checked before any subject is processed.")
    ref_plain = pd.read_csv(p3f).set_index("subject")["kappa_mdm"]
    p3g = pd.read_csv(p3gf)
    gate_mask = _gate_mask(p3g)
    gate_subjects = p3g.loc[gate_mask, "subject"].tolist()
    alpha_gate = P.bonferroni_alpha(len(gate_subjects)) if gate_subjects else float("nan")
    print(f"gate-passing subjects (from phase 3g): {gate_subjects}")
    if gate_subjects:
        print(f"  Bonferroni alpha for gate set = .05/{len(gate_subjects)} = {alpha_gate:.5f}")
    print(f"  calibration k per class: {k_cal}")

    def manual_stretch(C):
        log_C = logm(C)
        disp = np.mean(np.linalg.norm(log_C, axis=(1, 2))**2)
        return powm(C, np.sqrt(1.0 / disp))

    def recenter(C):
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            M = mean_riemann(C)
            conv_msgs = [
                str(x.message) for x in w_list
                if issubclass(x.category, UserWarning) and "Convergence" in str(x.message)
            ]
            if conv_msgs:
                raise SystemExit(
                    f"recenter() failed: mean_riemann did not converge: "
                    f"{'; '.join(conv_msgs)}")
        M_inv_sqrt = invsqrtm(M)
        return M_inv_sqrt @ C @ M_inv_sqrt

    def split_cal_eval(C, y, k):
        cal_idx, eval_idx = [], []
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            cal_idx.extend(cls_idx[:k].tolist())
            eval_idx.extend(cls_idx[k:].tolist())
        cal_idx = np.array(cal_idx)
        eval_idx = np.array(eval_idx)
        return C[cal_idx], y[cal_idx], C[eval_idx], y[eval_idx]

    ds = _dataset(spec)
    first_subj = subjects[0]
    print(f"\n=== self-checks (subject {first_subj}) ===")
    d = _prepare(spec, first_subj, ds)
    Xtr, ytr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
    Xte, yte = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
    Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr)
    Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte)
    Ctr_rc = recenter(Ctr)
    Cte_rc = recenter(Cte)

    for name, C_rc in (("train", Ctr_rc), ("test", Cte_rc)):
        M = mean_riemann(C_rc)
        err = np.linalg.norm(M - np.eye(M.shape[0]))
        print(f"  A[{name}]. ||mean_riemann(recentered) - I||_F = {err:.2e}  "
              f"{'PASS' if err < 1e-6 else 'FAIL'}")
        if err >= 1e-6:
            raise SystemExit(f"Check A[{name}] failed.")

    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred_orig = cross_val_predict(MDM(), Ctr, ytr, cv=cv)
    pred_rc = cross_val_predict(MDM(), Ctr_rc, ytr, cv=cv)
    n_diff = int((pred_orig != pred_rc).sum())
    print(f"  B. within-session CV: {n_diff}/{len(ytr)} predictions differ  "
          f"{'PASS' if n_diff == 0 else 'FAIL'}")
    if n_diff != 0:
        raise SystemExit(f"Check B failed.")

    print(f"  Exact sub-check (first_subj={first_subj}):")
    M_first = mean_riemann(Ctr)
    for t in (0.5, 0.25, -0.5):
        A_t = powm(M_first, t)
        Ctr_t = A_t @ Ctr @ A_t.T
        Ctr_t_rc = recenter(Ctr_t)
        err = np.linalg.norm(Ctr_t_rc - Ctr_rc)
        norm = np.linalg.norm(Ctr_rc)
        rel = err / norm if norm > 0 else err
        print(f"     t={t:+.2f}: rel err = {rel:.2e}  {'PASS' if rel < 1e-8 else 'FAIL'}")
        if rel >= 1e-8:
            raise SystemExit(f"Exact sub-check failed at t={t}.")

    print(f"  Pre-TLRotate centering check:")
    m_src = mean_riemann(Ctr_rc)
    m_tgt = mean_riemann(Cte_rc)
    err_src = np.linalg.norm(m_src - np.eye(m_src.shape[0]))
    err_tgt = np.linalg.norm(m_tgt - np.eye(m_tgt.shape[0]))
    print(f"     source ||M-I|| = {err_src:.2e}, target ||M-I|| = {err_tgt:.2e}  "
          f"{'PASS' if max(err_src, err_tgt) < 1e-6 else 'FAIL'}")
    if max(err_src, err_tgt) >= 1e-6:
        raise SystemExit(f"Pre-TLRotate centering check failed.")

    if spec.key == "bnci2015_001" and 11 in subjects:
        print(f"  C. positive control on S11 with pure rotation:")
        d11 = _prepare(spec, 11, ds)
        X11, y11 = P.epoch_band(d11["raw_tr"], P.FMIN, P.FMAX)
        C11 = Covariances(estimator=P.COV_ESTIMATOR).transform(X11)
        n = len(y11)
        half = n // 2
        C_train, y_train = C11[:half], y11[:half]
        C_test, y_test = C11[half:], y11[half:]

        rng = np.random.default_rng(42)
        n_ch = C11.shape[1]
        Q, _ = np.linalg.qr(rng.standard_normal((n_ch, n_ch)))
        C_test_rot = Q @ C_test @ Q.T

        C_train_rc = recenter(C_train)
        C_test_rot_rc = recenter(C_test_rot)

        Ccal_rc_ref, ycal_ref, Ceval_rc_ref, yeval_ref = split_cal_eval(C_test_rc_ref := recenter(C_test), y_test, k_cal)
        mdm_ref = MDM().fit(C_train_rc, y_train)
        k_ref = cohen_kappa_score(yeval_ref, mdm_ref.predict(Ceval_rc_ref))

        Ccal_rc, ycal, Ceval_rc, yeval = split_cal_eval(C_test_rot_rc, y_test, k_cal)
        mdm_i = MDM().fit(C_train_rc, y_train)
        k_i = cohen_kappa_score(yeval, mdm_i.predict(Ceval_rc))

        C_test_rot_sc = manual_stretch(C_test_rot_rc)
        Ccal_sc, _, Ceval_sc, _ = split_cal_eval(C_test_rot_sc, y_test, k_cal)
        C_train_sc = manual_stretch(C_train_rc)

        X_c = np.concatenate([C_train_sc, Ccal_sc])
        y_c = np.concatenate([y_train, ycal])
        dom_c = np.array(["src"] * len(y_train) + ["tgt"] * len(ycal))
        Xe_c, ye_c = encode_domains(X_c, y_c, dom_c)
        R_c = TLRotate(target_domain="tgt", metric="euclid").fit(Xe_c, ye_c).rotations_["src"]
        C_train_rot_c = R_c @ C_train_sc @ R_c.T

        mdm_ii = MDM().fit(C_train_rot_c, y_train)
        k_ii = cohen_kappa_score(yeval, mdm_ii.predict(Ceval_sc))

        C_fit = np.concatenate([C_train_rc, Ccal_rc])
        y_fit = np.concatenate([y_train, ycal])
        mdm_iii = MDM().fit(C_fit, y_fit)
        k_iii = cohen_kappa_score(yeval, mdm_iii.predict(Ceval_rc))

        print(f"     k_ref (no rotation) = {k_ref:.3f}")
        print(f"     (i) recentered MDM  k = {k_i:.3f}")
        print(f"     (ii) RPA            k = {k_ii:.3f}")
        print(f"     (iii) naive         k = {k_iii:.3f}")

        if k_ref - k_i <= 0.2:
            raise SystemExit(f"Check C uninformative: plain MDM dropped only {k_ref - k_i:.3f} (need >0.2).")

        ok_C = (k_ii > k_i + 0.1)
        print(f"     {'PASS' if ok_C else 'FAIL'}  (need k_RPA > k_rc-MDM + 0.1)")
        if not ok_C:
            raise SystemExit("Check C failed: RPA does not recover from pure rotation.")
    else:
        print(f"  C. skipped (only runs on bnci2015_001 with subject 11)")

    print("=== all self-checks passed ===\n")

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "phase3j_decoders.csv"

    done = {}
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path).set_index("subject")
        for s_ in prev.index:
            f = Path(nulls_dir) / f"perm_null_3j_S{s_}.npz"
            if f.exists():
                done[int(s_)] = prev.loc[s_].to_dict()
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
        print(f"[resume] {len(todo)} to run: {todo}", flush=True)

    rows = [dict(subject=k, **v) for k, v in sorted(done.items())]
    for subj in todo:
        print(f"\n=== Subject {subj} ({todo.index(subj)+1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        Xtr_b, ytr_b = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte_b, yte_b = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        P.check_labels(ytr_b, yte_b, spec)
        Ctr = Covariances(estimator=P.COV_ESTIMATOR).transform(Xtr_b)
        Cte = Covariances(estimator=P.COV_ESTIMATOR).transform(Xte_b)

        Ctr_rc = recenter(Ctr)
        Cte_rc = recenter(Cte)

        for name, C_rc in (("train", Ctr_rc), ("test", Cte_rc)):
            M = mean_riemann(C_rc)
            err = np.linalg.norm(M - np.eye(M.shape[0]))
            if err >= 1e-6:
                raise SystemExit(f"Check A[{name}] failed for S{subj}: ||M-I||_F = {err:.2e}")

        k_plain_recomputed = cohen_kappa_score(yte_b, MDM().fit(Ctr, ytr_b).predict(Cte))
        if subj in ref_plain.index:
            drift = abs(k_plain_recomputed - float(ref_plain.loc[subj]))
            if drift > 1e-9:
                raise SystemExit(
                    f"SELF-CHECK FAILED for S{subj}: plain MDM kappa {k_plain_recomputed:.10f} "
                    f"!= phase3_comparison {float(ref_plain.loc[subj]):.10f} (drift {drift:.2e})")

        Ccal_rc, ycal, Ceval_rc, yeval = split_cal_eval(Cte_rc, yte_b, k_cal)
        print(f"  cal: {len(ycal)} trials, eval: {len(yeval)} trials", flush=True)

        mdm_i = MDM().fit(Ctr_rc, ytr_b)
        k_i = cohen_kappa_score(yeval, mdm_i.predict(Ceval_rc))

        C_fit = np.concatenate([Ctr_rc, Ccal_rc])
        y_fit = np.concatenate([ytr_b, ycal])
        mdm_iii = MDM().fit(C_fit, y_fit)
        k_iii = cohen_kappa_score(yeval, mdm_iii.predict(Ceval_rc))

        Ctr_sc = manual_stretch(Ctr_rc)
        Cte_sc = manual_stretch(Cte_rc)
        Ccal_sc, _, Ceval_sc, _ = split_cal_eval(Cte_sc, yte_b, k_cal)

        X = np.concatenate([Ctr_sc, Ccal_sc])
        y = np.concatenate([ytr_b, ycal])
        dom = np.array(["src"] * len(ytr_b) + ["tgt"] * len(ycal))
        Xe, ye = encode_domains(X, y, dom)
        R = TLRotate(target_domain="tgt", metric="euclid").fit(Xe, ye).rotations_["src"]
        Ctr_rot = R @ Ctr_sc @ R.T

        mdm_ii = MDM().fit(Ctr_rot, ytr_b)
        k_ii = cohen_kappa_score(yeval, mdm_ii.predict(Ceval_sc))

        p_i = float("nan")
        p_ii = float("nan")
        p_iii = float("nan")
        null_i = null_ii = null_iii = None

        if subj in gate_subjects:
            def one_perm(i):
                rng = np.random.default_rng(P.SEED + i)
                ytr_p = rng.permutation(ytr_b)
                ycal_p = rng.permutation(ycal)

                mdm_i_p = MDM().fit(Ctr_rc, ytr_p)
                k_i_p = cohen_kappa_score(yeval, mdm_i_p.predict(Ceval_rc))

                y_fit_p = np.concatenate([ytr_p, ycal_p])
                mdm_iii_p = MDM().fit(C_fit, y_fit_p)
                k_iii_p = cohen_kappa_score(yeval, mdm_iii_p.predict(Ceval_rc))

                y_p = np.concatenate([ytr_p, ycal_p])
                Xe_p, ye_p = encode_domains(X, y_p, dom)
                R_p = TLRotate(target_domain="tgt", metric="euclid").fit(Xe_p, ye_p).rotations_["src"]
                Ctr_rot_p = R_p @ Ctr_sc @ R_p.T
                mdm_ii_p = MDM().fit(Ctr_rot_p, ytr_p)
                k_ii_p = cohen_kappa_score(yeval, mdm_ii_p.predict(Ceval_sc))

                return k_i_p, k_ii_p, k_iii_p

            print(f"  running {n_perm} permutations...", flush=True)
            nulls = Parallel(n_jobs=n_jobs)(
                delayed(one_perm)(i) for i in tqdm(range(n_perm), ncols=80))
            null_i = np.array([x[0] for x in nulls])
            null_ii = np.array([x[1] for x in nulls])
            null_iii = np.array([x[2] for x in nulls])

            p_i = P.perm_pvalue(null_i, k_i, n_perm)
            p_ii = P.perm_pvalue(null_ii, k_ii, n_perm)
            p_iii = P.perm_pvalue(null_iii, k_iii, n_perm)

        def safe_mean(a):
            if a is None: return float("nan")
            return float(a.mean()) if len(a) > 0 else float("nan")

        def safe_p95(a):
            if a is None: return float("nan")
            return float(np.percentile(a, 95)) if len(a) > 0 else float("nan")

        rows.append(dict(
            subject=subj,
            kappa_plain=k_plain_recomputed,
            kappa_rcmdm=k_i, p_rcmdm=p_i,
            kappa_rpa=k_ii, p_rpa=p_ii,
            kappa_naive=k_iii, p_naive=p_iii,
            null_rcmdm_mean=safe_mean(null_i), null_rcmdm_p95=safe_p95(null_i),
            null_rpa_mean=safe_mean(null_ii), null_rpa_p95=safe_p95(null_ii),
            null_naive_mean=safe_mean(null_iii), null_naive_p95=safe_p95(null_iii),
        ))
        if subj in gate_subjects:
            np.savez(Path(nulls_dir) / f"perm_null_3j_S{subj}.npz",
                     rcmdm=null_i, rpa=null_ii, naive=null_iii)
        el = time.time() - t0
        remaining = len(todo) - todo.index(subj) - 1
        print(f"  k_plain={k_plain_recomputed:.3f}  k_rcMDM={k_i:.3f}  "
              f"k_RPA={k_ii:.3f}  k_naive={k_iii:.3f}", flush=True)
        if subj in gate_subjects:
            print(f"  p_rcMDM={p_i:.4f}  p_RPA={p_ii:.4f}  p_naive={p_iii:.4f}", flush=True)
        print(f"  [{el/60:.1f} min; {remaining} left -> ~{el*remaining/3600:.1f} h]", flush=True)
        pd.DataFrame(rows).sort_values("subject").to_csv(csv_path, index=False)

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}")
    print(df.round(4).to_string(index=False))

    n_subj = len(subjects)
    alpha_full = P.bonferroni_alpha(n_subj)
    print(f"\n=== 4-decoder family (FBCSP, MDM, rc-MDM, RPA) ===")
    print(f"full-cohort Bonferroni alpha = .05/{n_subj} = {alpha_full:.6f}")
    print(f"  x4 decoders: {alpha_full/4:.6f}")
    if gate_subjects:
        print(f"gate-set Bonferroni alpha = .05/{len(gate_subjects)} = {alpha_gate:.6f}")
        print(f"  x4 decoders: {alpha_gate/4:.6f}")
        gate_df = df[df["subject"].isin(gate_subjects)]
        for col, name in (("p_rcmdm", "rc-MDM"), ("p_rpa", "RPA"), ("p_naive", "naive")):
            sig = gate_df[gate_df[col] < alpha_gate]["subject"].tolist()
            print(f"  {name}: p < {alpha_gate:.5f}: {sig or 'none'}")

    print("\nNOTE: transductive — test-session mean and scale use all test trials. "
          "Causal variant would use calibration-only mean and scale.")
    return df


def phase3k(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.base import invsqrtm
    import warnings
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    if spec.key != "bnci2015_001":
        raise SystemExit(
            f"phase3k only runs on bnci2015_001 (S8-S11 have session 2C). "
            f"Got {spec.key}.")

    p3f = Path(out_dir) / "phase3_comparison.csv"
    if not p3f.exists():
        raise SystemExit(
            f"FAIL: {p3f} not found. Phase 3k's drift check needs phase 3 first:\n"
            f"    python run_phase.py --phase 3 --dataset {spec.key}\n"
            f"Checked before any subject is processed.")
    ref_plain = pd.read_csv(p3f).set_index("subject")["kappa_mdm"]

    def recenter_with(C, M):
        M_inv_sqrt = invsqrtm(M)
        return M_inv_sqrt @ C @ M_inv_sqrt

    def recenter(C):
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            M = mean_riemann(C)
            conv_msgs = [
                str(x.message) for x in w_list
                if issubclass(x.category, UserWarning) and "Convergence" in str(x.message)
            ]
            if conv_msgs:
                raise SystemExit(
                    f"recenter() failed: mean_riemann did not converge: "
                    f"{'; '.join(conv_msgs)}")
        return recenter_with(C, M)

    def subsample_per_class(C, y, n_per_class, rng):
        idx = []
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            if len(cls_idx) < n_per_class:
                raise SystemExit(
                    f"subsample_per_class: class {cls} has only {len(cls_idx)} "
                    f"trials, need {n_per_class}")
            idx.extend(rng.choice(cls_idx, size=n_per_class, replace=False).tolist())
        idx = np.array(idx)
        return C[idx], y[idx]

    ds = _dataset(spec)

    targets = []
    for subj in subjects:
        data = P.load_subject(spec, subj, ds)
        k_tr, k_te, unused = P.session_keys(data, spec)
        if unused:
            targets.append((subj, k_tr, k_te, unused[0], data))
    print(f"subjects with a third session: {[t[0] for t in targets]}")
    if not targets:
        raise SystemExit(
            "No subject in this range has a third session. Run with "
            "--subjects 8-11 for bnci2015_001.")

    print(f"  n_perm = {n_perm}, subsample per class = {SUBSAMPLE_PER_CLASS}, draws = {N_SUBSAMPLE_DRAWS}")
    print("  exploratory only; no recovery verdict is emitted\n")

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_dir) / "phase3k_multisession.csv"

    rows = []
    for subj, k_A, k_B, k_C, data in targets:
        print(f"\n=== Subject {subj} (sessions {k_A}->{k_B}, {k_A}->{k_C}, "
              f"{k_B}->{k_C}, {k_A}+{k_B}->{k_C}) ===", flush=True)
        t0 = time.time()

        raw_A = P.load_raw_session(data[k_A])
        raw_B = P.load_raw_session(data[k_B])
        raw_C = P.load_raw_session(data[k_C])

        XA, yA = P.epoch_band(raw_A, P.FMIN, P.FMAX)
        XB, yB = P.epoch_band(raw_B, P.FMIN, P.FMAX)
        XC, yC = P.epoch_band(raw_C, P.FMIN, P.FMAX)
        P.check_labels(yA, yC, spec)
        P.check_labels(yB, yC, spec)

        CA = Covariances(estimator=P.COV_ESTIMATOR).transform(XA)
        CB = Covariances(estimator=P.COV_ESTIMATOR).transform(XB)
        CC = Covariances(estimator=P.COV_ESTIMATOR).transform(XC)

        k_AB_plain = cohen_kappa_score(yB, MDM().fit(CA, yA).predict(CB))
        if subj in ref_plain.index:
            drift = abs(k_AB_plain - float(ref_plain.loc[subj]))
            if drift > 1e-9:
                raise SystemExit(
                    f"SELF-CHECK FAILED for S{subj}: A->B plain MDM kappa "
                    f"{k_AB_plain:.10f} != phase3_comparison "
                    f"{float(ref_plain.loc[subj]):.10f} (drift {drift:.2e}). "
                    f"The A/B loading path changed; do not use these numbers.")
            print(f"  drift check: A->B plain MDM kappa {k_AB_plain:.10f} matches", flush=True)
        else:
            print(f"  [warn] S{subj} not in phase3_comparison.csv; drift check skipped.", flush=True)

        CA_rc = recenter(CA)
        CB_rc = recenter(CB)
        CC_rc = recenter(CC)

        configs = {
            "A_to_C": (CA, yA, CA_rc),
            "B_to_C": (CB, yB, CB_rc),
            "AB_full_to_C": (np.concatenate([CA, CB]), np.concatenate([yA, yB]), np.concatenate([CA_rc, CB_rc])),
        }

        for config_name, (C_train, y_train, C_train_rc) in configs.items():
            k_plain = cohen_kappa_score(yC, MDM().fit(C_train, y_train).predict(CC))
            k_rc = cohen_kappa_score(yC, MDM().fit(C_train_rc, y_train).predict(CC_rc))

            def one_perm(i):
                rng_p = np.random.default_rng(P.SEED + i)
                ytr_p = rng_p.permutation(y_train)
                k_p_plain = cohen_kappa_score(yC, MDM().fit(C_train, ytr_p).predict(CC))
                k_p_rc = cohen_kappa_score(yC, MDM().fit(C_train_rc, ytr_p).predict(CC_rc))
                return k_p_plain, k_p_rc

            nulls = Parallel(n_jobs=n_jobs)(delayed(one_perm)(i) for i in tqdm(range(n_perm), desc=f"S{subj} {config_name}", ncols=80))
            null_plain = np.array([x[0] for x in nulls])
            null_rc = np.array([x[1] for x in nulls])

            p_plain = P.perm_pvalue(null_plain, k_plain, n_perm)
            p_rc = P.perm_pvalue(null_rc, k_rc, n_perm)

            rows.append(dict(
                subject=subj, config=config_name, n_train=int(len(y_train)),
                kappa_plain=k_plain, p_plain=p_plain,
                kappa_rc=k_rc, p_rc=p_rc,
                null_plain_mean=float(null_plain.mean()), null_plain_p95=float(np.percentile(null_plain, 95)),
                null_rc_mean=float(null_rc.mean()), null_rc_p95=float(np.percentile(null_rc, 95)),
                is_s11=bool(subj == 11),
            ))
            np.savez(Path(nulls_dir) / f"perm_null_3k_S{subj}_{config_name}.npz", plain=null_plain, rc=null_rc)
            print(f"  {config_name:14s} n={len(y_train):3d}  plain={k_plain:+.3f} (p={p_plain:.4f})  rc={k_rc:+.3f} (p={p_rc:.4f})", flush=True)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

        sub_plain_list = []
        sub_rc_list = []

        for j in range(N_SUBSAMPLE_DRAWS):
            rng_sub = np.random.default_rng(P.SEED + j)
            CA_sub, yA_sub = subsample_per_class(CA, yA, SUBSAMPLE_PER_CLASS, rng_sub)
            CB_sub, yB_sub = subsample_per_class(CB, yB, SUBSAMPLE_PER_CLASS, rng_sub)
            C_sub = np.concatenate([CA_sub, CB_sub])
            y_sub = np.concatenate([yA_sub, yB_sub])
            CA_sub_rc = recenter(CA_sub)
            CB_sub_rc = recenter(CB_sub)
            C_sub_rc = np.concatenate([CA_sub_rc, CB_sub_rc])

            k_p = cohen_kappa_score(yC, MDM().fit(C_sub, y_sub).predict(CC))
            k_r = cohen_kappa_score(yC, MDM().fit(C_sub_rc, y_sub).predict(CC_rc))
            sub_plain_list.append(k_p)
            sub_rc_list.append(k_r)

        mean_sub_plain = float(np.mean(sub_plain_list))
        min_sub_plain = float(np.min(sub_plain_list))
        max_sub_plain = float(np.max(sub_plain_list))
        mean_sub_rc = float(np.mean(sub_rc_list))
        min_sub_rc = float(np.min(sub_rc_list))
        max_sub_rc = float(np.max(sub_rc_list))

        # Rule (2) needs per-draw values against both single-session baselines; store the count.
        base = {r["config"]: r for r in rows if r["subject"] == subj}
        n_beat_plain = int(sum((k > base["A_to_C"]["kappa_plain"]) and (k > base["B_to_C"]["kappa_plain"])
                               for k in sub_plain_list))
        n_beat_rc = int(sum((k > base["A_to_C"]["kappa_rc"]) and (k > base["B_to_C"]["kappa_rc"])
                            for k in sub_rc_list))

        rng_0 = np.random.default_rng(P.SEED)
        CA_sub0, yA_sub0 = subsample_per_class(CA, yA, SUBSAMPLE_PER_CLASS, rng_0)
        CB_sub0, yB_sub0 = subsample_per_class(CB, yB, SUBSAMPLE_PER_CLASS, rng_0)
        C_sub0 = np.concatenate([CA_sub0, CB_sub0])
        y_sub0 = np.concatenate([yA_sub0, yB_sub0])
        CA_sub0_rc = recenter(CA_sub0)
        CB_sub0_rc = recenter(CB_sub0)
        C_sub0_rc = np.concatenate([CA_sub0_rc, CB_sub0_rc])

        config_name = "AB_sub_to_C"
        n_train = len(y_sub0)
        k0_plain = cohen_kappa_score(yC, MDM().fit(C_sub0, y_sub0).predict(CC))
        k0_rc = cohen_kappa_score(yC, MDM().fit(C_sub0_rc, y_sub0).predict(CC_rc))

        def one_perm_sub(i):
            rng_p = np.random.default_rng(P.SEED + i)
            ytr_p = rng_p.permutation(y_sub0)
            k_p_plain = cohen_kappa_score(yC, MDM().fit(C_sub0, ytr_p).predict(CC))
            k_p_rc = cohen_kappa_score(yC, MDM().fit(C_sub0_rc, ytr_p).predict(CC_rc))
            return k_p_plain, k_p_rc

        nulls = Parallel(n_jobs=n_jobs)(delayed(one_perm_sub)(i) for i in tqdm(range(n_perm), desc=f"S{subj} {config_name}", ncols=80))
        null_plain = np.array([x[0] for x in nulls])
        null_rc = np.array([x[1] for x in nulls])

        p_plain = P.perm_pvalue(null_plain, k0_plain, n_perm)
        p_rc = P.perm_pvalue(null_rc, k0_rc, n_perm)

        rows.append(dict(
            subject=subj, config=config_name, n_train=n_train,
            kappa_plain=mean_sub_plain, p_plain=p_plain,
            kappa_rc=mean_sub_rc, p_rc=p_rc,
            sub_plain_k0=k0_plain, sub_rc_k0=k0_rc,
            sub_plain_min=min_sub_plain, sub_plain_max=max_sub_plain,
            sub_rc_min=min_sub_rc, sub_rc_max=max_sub_rc,
            n_draws_beat_both_plain=n_beat_plain, n_draws_beat_both_rc=n_beat_rc,
            null_plain_mean=float(null_plain.mean()), null_plain_p95=float(np.percentile(null_plain, 95)),
            null_rc_mean=float(null_rc.mean()), null_rc_p95=float(np.percentile(null_rc, 95)),
            is_s11=bool(subj == 11),
        ))
        np.savez(Path(nulls_dir) / f"perm_null_3k_S{subj}_{config_name}.npz", plain=null_plain, rc=null_rc,
                 draws_plain=np.array(sub_plain_list), draws_rc=np.array(sub_rc_list))
        print(f"  {config_name:14s} n={n_train:3d}  plain={mean_sub_plain:+.3f} (min {min_sub_plain:+.3f}, max {max_sub_plain:+.3f}) (p_k0={p_plain:.4f})  rc={mean_sub_rc:+.3f} (min {min_sub_rc:+.3f}, max {max_sub_rc:+.3f}) (p_k0={p_rc:.4f})", flush=True)
        print(f"  draws beating BOTH single-session baselines: plain {n_beat_plain}/{N_SUBSAMPLE_DRAWS}, rc {n_beat_rc}/{N_SUBSAMPLE_DRAWS}", flush=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        el = time.time() - t0
        print(f"  [{el/60:.1f} min for S{subj}]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}")
    print(df.round(4).to_string(index=False))

    print("\n=== interpretation rules (recorded in R8; not applied here) ===")
    print("Multi-session training is supported only if BOTH:")
    print("  (1) AB_full_to_C > A_to_C and AB_full_to_C > B_to_C, and")
    print("  (2) AB_sub_to_C > A_to_C and AB_sub_to_C > B_to_C,")
    print("      where AB_sub_to_C is the mean of 20 draws, and at least 15 of 20")
    print("      draws individually beat both baselines.")
    print("If only AB_full_to_C wins, the gain is attributable to trial count.")
    print("S11 is confounded by the adaptive protocol (Faller et al., 2012);")
    print("its row is flagged is_s11=True and must be read with that caveat.")
    print("\nThis phase is exploratory. No recovery verdict is emitted.")
    return df


def phase3l(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    import mne
    import warnings
    from pyriemann.estimation import Covariances
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.distance import distance_riemann

    if spec.key != "bnci2015_001":
        raise SystemExit(
            f"phase3l only runs on bnci2015_001 (S8-S11 have session 2C). "
            f"Got {spec.key}.")

    ds = _dataset(spec)

    data_cache = {}
    for subj in [8, 9, 10, 11]:
        data_cache[subj] = P.load_subject(spec, subj, ds)

    def get_raw(subj, key):
        return P.load_raw_session(data_cache[subj][key])

    pairs = [
        (9, "0A", 9, "1B"),
        (11, "1B", 8, "0A"),
        (8, "1B", 8, "2C"),
        (8, "1B", 11, "2C"),
        (8, "2C", 11, "2C"),
    ]
    for subj1, key1, subj2, key2 in pairs:
        raw1 = get_raw(subj1, key1)
        raw2 = get_raw(subj2, key2)
        sfreq = raw1.info["sfreq"]
        n = int(10 * sfreq)
        d1 = raw1.get_data()[:, :n]
        d2 = raw2.get_data()[:, :n]
        max_diff = float(np.max(np.abs(d1 - d2)))
        min_corr = float(min(np.corrcoef(d1[i], d2[i])[0, 1] for i in range(d1.shape[0])))
        if max_diff == 0 or min_corr > 0.999:
            raise SystemExit(
                f"DUPLICATE: S{subj1} {key1} vs S{subj2} {key2} "
                f"max_diff={max_diff}, min_corr={min_corr}")
        print(f"  timing shared, data distinct: S{subj1} {key1} vs S{subj2} {key2} "
              f"max_diff={max_diff:.3e}, min_corr={min_corr:.4f}", flush=True)

    def mean_riemann_safe(C):
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            M = mean_riemann(C)
            conv_msgs = [
                str(x.message) for x in w_list
                if issubclass(x.category, UserWarning) and "Convergence" in str(x.message)
            ]
            if conv_msgs:
                raise SystemExit(
                    f"mean_riemann did not converge: {'; '.join(conv_msgs)}")
        return M

    def extract_rest(raw):
        r = raw.copy().filter(P.FMIN, P.FMAX, fir_design="firwin", verbose=False)
        events, _ = P.raw_events(r)
        ep = mne.Epochs(r, events, event_id=None, tmin=-2.5, tmax=-0.5,
                        baseline=None, preload=True, picks="eeg", verbose=False)
        ep = ep.resample(P.RESAMPLE_HZ)
        X = ep.get_data(copy=False)
        if len(X) != 200:
            print(f"  rest window: {len(X)} trials (expected 200)", flush=True)
        return X

    def compute(Cs):
        M_A = mean_riemann_safe(Cs[0])
        M_B = mean_riemann_safe(Cs[1])
        M_C = mean_riemann_safe(Cs[2])
        d_AB = distance_riemann(M_A, M_B)
        d_AC = distance_riemann(M_A, M_C)
        d_BC = distance_riemann(M_B, M_C)
        ratio = min(d_AB, d_BC) / d_AC
        return d_AB, d_AC, d_BC, ratio

    def bootstrap(Cs, n_boot=200):
        rng = np.random.default_rng(P.SEED)
        d_AB_l, d_AC_l, d_BC_l, ratio_l = [], [], [], []
        for _ in range(n_boot):
            C_A = Cs[0][rng.integers(0, len(Cs[0]), len(Cs[0]))]
            C_B = Cs[1][rng.integers(0, len(Cs[1]), len(Cs[1]))]
            C_C = Cs[2][rng.integers(0, len(Cs[2]), len(Cs[2]))]
            M_A = mean_riemann_safe(C_A)
            M_B = mean_riemann_safe(C_B)
            M_C = mean_riemann_safe(C_C)
            d_AB = distance_riemann(M_A, M_B)
            d_AC = distance_riemann(M_A, M_C)
            d_BC = distance_riemann(M_B, M_C)
            ratio = min(d_AB, d_BC) / d_AC
            d_AB_l.append(d_AB)
            d_AC_l.append(d_AC)
            d_BC_l.append(d_BC)
            ratio_l.append(ratio)
        return (np.median(d_AB_l), np.percentile(d_AB_l, 2.5), np.percentile(d_AB_l, 97.5),
                np.median(d_AC_l), np.percentile(d_AC_l, 2.5), np.percentile(d_AC_l, 97.5),
                np.median(d_BC_l), np.percentile(d_BC_l, 2.5), np.percentile(d_BC_l, 97.5),
                np.median(ratio_l), np.percentile(ratio_l, 2.5), np.percentile(ratio_l, 97.5))

    rows = []
    for subj in [8, 9, 10, 11]:
        data = data_cache[subj]
        k_A, k_B, unused = P.session_keys(data, spec)
        k_C = unused[0]
        raw_A = get_raw(subj, k_A)
        raw_B = get_raw(subj, k_B)
        raw_C = get_raw(subj, k_C)

        for window in ["rest", "task"]:
            if window == "rest":
                X_A = extract_rest(raw_A)
                X_B = extract_rest(raw_B)
                X_C = extract_rest(raw_C)
                if len(X_A) < 199 or len(X_B) < 199 or len(X_C) < 199:
                    raise SystemExit(
                        f"S{subj} rest window: trial counts {len(X_A)}, {len(X_B)}, {len(X_C)} < 199")
            else:
                X_A, _ = P.epoch_band(raw_A, P.FMIN, P.FMAX)
                X_B, _ = P.epoch_band(raw_B, P.FMIN, P.FMAX)
                X_C, _ = P.epoch_band(raw_C, P.FMIN, P.FMAX)

            Cs = [
                Covariances(estimator=P.COV_ESTIMATOR).transform(X_A),
                Covariances(estimator=P.COV_ESTIMATOR).transform(X_B),
                Covariances(estimator=P.COV_ESTIMATOR).transform(X_C),
            ]
            d_AB, d_AC, d_BC, ratio = compute(Cs)
            (d_AB_med, d_AB_lo, d_AB_hi,
             d_AC_med, d_AC_lo, d_AC_hi,
             d_BC_med, d_BC_lo, d_BC_hi,
             ratio_med, ratio_lo, ratio_hi) = bootstrap(Cs)

            rows.append(dict(
                subject=subj, window=window,
                n_A=len(Cs[0]), n_B=len(Cs[1]), n_C=len(Cs[2]),
                d_AB=d_AB, d_AB_lo=d_AB_lo, d_AB_hi=d_AB_hi,
                d_AC=d_AC, d_AC_lo=d_AC_lo, d_AC_hi=d_AC_hi,
                d_BC=d_BC, d_BC_lo=d_BC_lo, d_BC_hi=d_BC_hi,
                ratio=ratio, ratio_lo=ratio_lo, ratio_hi=ratio_hi,
            ))
            print(f"S{subj} {window}: d_AB={d_AB:.3f} [{d_AB_lo:.3f},{d_AB_hi:.3f}]  "
                  f"d_AC={d_AC:.3f} [{d_AC_lo:.3f},{d_AC_hi:.3f}]  "
                  f"d_BC={d_BC:.3f} [{d_BC_lo:.3f},{d_BC_hi:.3f}]  "
                  f"ratio={ratio:.3f} [{ratio_lo:.3f},{ratio_hi:.3f}]", flush=True)

    out_path = Path(out_dir) / "phase3l_session_distance.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")

    print("\n=== S11 rest-window verdict ===")
    s11_rest = [r for r in rows if r["subject"] == 11 and r["window"] == "rest"]
    if not s11_rest:
        print("S11 rest row not found.")
    else:
        r = s11_rest[0]
        cond1 = r["d_AC_hi"] < r["d_AB_lo"] and r["d_AC_hi"] < r["d_BC_lo"]
        others = [x["ratio"] for x in rows if x["subject"] in (8, 9, 10) and x["window"] == "rest"]
        cond2 = r["ratio"] > max(others) if others else False
        print(f"  cond1 (d_AC interval below both d_AB and d_BC): {cond1}")
        print(f"  cond2 (S11 ratio > max of S8-S10 ratios): {cond2}")
        if cond1 and cond2:
            print("  => consistent with an electrode-placement contribution")
        elif cond1 or cond2:
            print("  => insufficient evidence")
        else:
            print("  => 1B is not an outlier at rest; electrode explanation not supported")

    print("\n=== secondary check: first 13 s (descriptive only, not part of the verdict) ===")
    for subj in [8, 9, 10, 11]:
        data = data_cache[subj]
        k_A, k_B, unused = P.session_keys(data, spec)
        k_C = unused[0]
        Ms = []
        for key in [k_A, k_B, k_C]:
            raw = get_raw(subj, key)
            r = raw.copy().filter(P.FMIN, P.FMAX, fir_design="firwin", verbose=False)
            r = r.resample(P.RESAMPLE_HZ)
            sfreq = r.info["sfreq"]
            start = int(0.5 * sfreq)
            end = int(12.5 * sfreq)
            segment = r.get_data()[:, start:end]
            n_win = 6
            win_len = segment.shape[1] // n_win
            Cs = []
            for w in range(n_win):
                seg = segment[:, w * win_len:(w + 1) * win_len]
                C = Covariances(estimator=P.COV_ESTIMATOR).transform(seg[np.newaxis, ...])
                Cs.append(C[0])
            Ms.append(mean_riemann_safe(np.array(Cs)))
        # Insert-time fix: the draft printed only trace(mean) per session, which compares nothing
        # across sessions. Same three distances as the main analysis, from 6 windows each.
        s_AB = distance_riemann(Ms[0], Ms[1])
        s_AC = distance_riemann(Ms[0], Ms[2])
        s_BC = distance_riemann(Ms[1], Ms[2])
        print(f"  S{subj}: d_AB={s_AB:.3f}  d_AC={s_AC:.3f}  d_BC={s_BC:.3f}  "
              f"ratio={min(s_AB, s_BC) / s_AC:.3f}  (6 windows per session)", flush=True)

    return df


# ---------------------------------------------------------------------------
# phase 3m -- calibration curve (R9 section 1; docs/R9_code_plan.md)
# ---------------------------------------------------------------------------
# Pinned before running (docs/revision_notes.md R9):
CAL_K_LIST = (0, 5, 10, 20, 30)          # calibration trials per class
CAL_N_EVAL_PER_CLASS = 20                # fixed evaluation block: LAST 20 trials per class
CAL_METHODS = ("A_plain", "B_rc_cal", "C_rc_pool", "D_target_only")
CAL_PERM_K = 30                          # permutation test only at this k
CAL_PERM_METHODS = ("B_rc_cal", "C_rc_pool", "D_target_only")
CAL_CURVE_COLS = ("subject", "k", "method", "kappa", "n_cal", "n_eval")
CAL_PERM_COLS = ("subject", "method", "k", "observed_kappa", "p_value",
                 "n_perm", "null_mean", "null_std")


def _cal_reference_mean(covs, ctx=""):
    """Riemannian mean with an explicit convergence check (3i convention).

    The calibration block can be as small as 10 matrices (k=5, two classes), so silent
    non-convergence is unacceptable: a convergence warning from mean_riemann aborts.
    """
    import warnings
    from pyriemann.utils.mean import mean_riemann
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        M = mean_riemann(covs)
    for w in caught:
        if "converg" in str(w.message).lower():
            raise SystemExit(
                f"mean_riemann did not converge ({ctx}, n={covs.shape[0]}): {w.message}")
    return M


def _cal_recenter(covs, ref):
    """Congruence recentering: C_i -> R C_i R, with R = ref^{-1/2}."""
    from pyriemann.utils.base import invsqrtm
    R_ = invsqrtm(ref)
    return R_ @ covs @ R_


def _cal_split_eval_and_cal(y_test, n_eval_per_class=CAL_N_EVAL_PER_CLASS, k_list=CAL_K_LIST):
    """Evaluation = last n_eval_per_class per class; calibration(k) = first k per class.

    Asserts disjointness for every k (R9 self-check 1).
    """
    eval_parts, cal_parts = [], {k: [] for k in k_list if k > 0}
    for c in np.unique(y_test):
        idx = np.flatnonzero(y_test == c)
        if idx.size < n_eval_per_class:
            raise AssertionError(f"class {c}: only {idx.size} trials (< {n_eval_per_class})")
        eval_parts.append(idx[-n_eval_per_class:])
        for k in k_list:
            if k == 0:
                continue
            if idx.size < k + n_eval_per_class:
                raise AssertionError(
                    f"class {c}: {idx.size} trials < {k + n_eval_per_class} required for k={k}")
            cal_parts[k].append(idx[:k])
    eval_idx = np.sort(np.concatenate(eval_parts))
    cal_idx = {0: np.array([], dtype=int)}
    for k in k_list:
        if k == 0:
            continue
        cal = np.sort(np.concatenate(cal_parts[k]))
        if np.intersect1d(cal, eval_idx).size:
            raise AssertionError(f"k={k}: calibration and evaluation overlap")
        cal_idx[k] = cal
    return eval_idx, cal_idx


def _cal_perm_task(i, covs_tr_rc, y_tr, covs_trC_rc, covs_cal_rc, y_cal, covs_eval_rc, y_eval):
    """One permutation. ytr_p is drawn FIRST from default_rng(SEED + i), so the training-label
    shuffle is identical to permutation i in phases 3b/3h/3i/3j; ycal_p is drawn next."""
    from sklearn.metrics import cohen_kappa_score
    from pyriemann.classification import MDM
    rng = np.random.default_rng(P.SEED + i)
    ytr_p = rng.permutation(y_tr)
    ycal_p = rng.permutation(y_cal)
    k_B = cohen_kappa_score(y_eval, MDM().fit(covs_tr_rc, ytr_p).predict(covs_eval_rc))
    k_C = cohen_kappa_score(
        y_eval, MDM().fit(covs_trC_rc, np.concatenate([ytr_p, ycal_p])).predict(covs_eval_rc))
    k_D = cohen_kappa_score(y_eval, MDM().fit(covs_cal_rc, ycal_p).predict(covs_eval_rc))
    return k_B, k_C, k_D


def _cal_subject_core(subj, covs_tr, y_tr, covs_te, y_te, is_gate, n_jobs, n_perm, ctx=""):
    """All of phase 3m for one subject, from covariances. No I/O.

    Returns (rows, perm_rows, nulls_or_None, kappa_A_full, y_cal_at_perm_k, y_eval).
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    from pyriemann.classification import MDM

    eval_idx, cal_idx_by_k = _cal_split_eval_and_cal(y_te)
    covs_eval, y_eval = covs_te[eval_idx], y_te[eval_idx]

    # Method A on the fixed eval block (reported at every k; constant in k)
    mdm_A = MDM().fit(covs_tr, y_tr)
    kappa_A_eval = float(cohen_kappa_score(y_eval, mdm_A.predict(covs_eval)))
    # for self-check 2: A on the FULL test session
    kappa_A_full = float(cohen_kappa_score(y_te, mdm_A.predict(covs_te)))

    rows = []

    def _add(k, method, kappa, n_cal):
        rows.append(dict(
            subject=subj, k=int(k), method=method,
            kappa=float(kappa) if kappa == kappa else np.nan,
            n_cal=int(n_cal), n_eval=int(eval_idx.size)))

    _add(0, "A_plain", kappa_A_eval, 0)
    for m in ("B_rc_cal", "C_rc_pool", "D_target_only"):
        _add(0, m, np.nan, 0)

    # k-independent pieces (session-1 side)
    s1_mean = _cal_reference_mean(covs_tr, ctx=f"{ctx}/session1")
    covs_tr_rc = _cal_recenter(covs_tr, s1_mean)
    mdm_B = MDM().fit(covs_tr_rc, y_tr)

    perm_rows, nulls, y_cal_perm = [], None, None
    for k in CAL_K_LIST[1:]:
        cal_idx = cal_idx_by_k[k]
        covs_cal, y_cal = covs_te[cal_idx], y_te[cal_idx]

        cal_mean = _cal_reference_mean(covs_cal, ctx=f"{ctx}/k={k}/cal")
        covs_cal_rc = _cal_recenter(covs_cal, cal_mean)
        covs_eval_rc = _cal_recenter(covs_eval, cal_mean)

        # B: train on session 1, evaluate on the eval block recentered by the CALIBRATION mean
        kappa_B = float(cohen_kappa_score(y_eval, mdm_B.predict(covs_eval_rc)))

        # C: B + pooled calibration trials (labels used)
        covs_trC_rc = np.concatenate([covs_tr_rc, covs_cal_rc], axis=0)
        y_trC = np.concatenate([y_tr, y_cal], axis=0)
        kappa_C = float(cohen_kappa_score(
            y_eval, MDM().fit(covs_trC_rc, y_trC).predict(covs_eval_rc)))

        # D: calibration block only. Eval and cal are recentered by the same mean; MDM is
        # congruence-invariant so this does not change kappa; kept for consistency with B, C.
        kappa_D = float(cohen_kappa_score(
            y_eval, MDM().fit(covs_cal_rc, y_cal).predict(covs_eval_rc)))

        _add(k, "A_plain", kappa_A_eval, 0)
        _add(k, "B_rc_cal", kappa_B, cal_idx.size)
        _add(k, "C_rc_pool", kappa_C, cal_idx.size)
        _add(k, "D_target_only", kappa_D, cal_idx.size)

        if is_gate and k == CAL_PERM_K:
            results = Parallel(n_jobs=n_jobs)(
                delayed(_cal_perm_task)(i, covs_tr_rc, y_tr, covs_trC_rc, covs_cal_rc, y_cal,
                                        covs_eval_rc, y_eval)
                for i in range(n_perm))
            B_, C_, D_ = zip(*results)
            nulls = {"B_rc_cal": np.asarray(B_, dtype=np.float64),
                     "C_rc_pool": np.asarray(C_, dtype=np.float64),
                     "D_target_only": np.asarray(D_, dtype=np.float64)}
            y_cal_perm = y_cal
            observed = {"B_rc_cal": kappa_B, "C_rc_pool": kappa_C, "D_target_only": kappa_D}
            for m in CAL_PERM_METHODS:
                null = nulls[m]
                perm_rows.append(dict(
                    subject=subj, method=m, k=CAL_PERM_K, observed_kappa=observed[m],
                    p_value=float(P.perm_pvalue(null, observed[m], n_perm)), n_perm=int(n_perm),
                    null_mean=float(null.mean()), null_std=float(null.std())))

    return rows, perm_rows, nulls, kappa_A_full, y_cal_perm, y_eval


def phase3m(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_perm=P.N_PERM, force=False):
    """Calibration curve: does a transfer failure persist once k labelled trials per class of
    the test session are available? RESUMABLE. Design and pinned settings: docs/R9_code_plan.md."""
    from pyriemann.estimation import Covariances

    p3f = Path(out_dir) / "phase3_comparison.csv"
    p3gf = Path(out_dir) / "phase3g_within_session.csv"
    for f, phase in ((p3f, "3"), (p3gf, "3g")):
        if not f.exists():
            raise SystemExit(
                f"FAIL: {f} not found. Phase 3m needs phase {phase} first:\n"
                f"    python run_phase.py --phase {phase} --dataset {spec.key}\n"
                f"Checked before any subject is processed.")
    ref_plain = pd.read_csv(p3f).set_index("subject")["kappa_mdm"]
    p3g = pd.read_csv(p3gf)
    # the gate, exactly as in phase 3i / 3j (per dataset; subject IDs repeat across datasets)
    gate_mask = _gate_mask(p3g)
    gate = set(int(s) for s in p3g.loc[gate_mask, "subject"].tolist())
    print(f"gate-passing subjects (from phase 3g): {sorted(gate)}")
    print(f"  k per class: {CAL_K_LIST}; eval block: last {CAL_N_EVAL_PER_CLASS} per class; "
          f"permutations: n={n_perm}, gate subjects only, k={CAL_PERM_K}, methods {CAL_PERM_METHODS}")

    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    curve_path = Path(out_dir) / "phase3m_calibration_curve.csv"
    perm_path = Path(out_dir) / "phase3m_perm_gate.csv"
    n_expected = len(CAL_K_LIST) * len(CAL_METHODS)

    def null_file(s):
        return Path(nulls_dir) / f"perm_null_3m_S{s}.npz"

    # resume: a subject counts as done only if ALL its rows (and, for gate subjects, its
    # permutation rows and null file) are present. Files are rewritten whole after every
    # subject, never appended, so a rerun or --force cannot leave duplicate rows.
    curve_rows, perm_rows_all, done = [], [], set()
    if not force and curve_path.exists():
        prev_c = pd.read_csv(curve_path)
        prev_p = pd.read_csv(perm_path) if perm_path.exists() else pd.DataFrame(columns=CAL_PERM_COLS)
        for s in sorted(set(int(x) for x in prev_c["subject"].unique())):
            ok = int((prev_c["subject"] == s).sum()) == n_expected
            if s in gate:
                ok = ok and int((prev_p["subject"] == s).sum()) == len(CAL_PERM_METHODS) \
                    and null_file(s).exists()
            if ok:
                done.add(s)
                curve_rows += prev_c[prev_c["subject"] == s].to_dict("records")
                perm_rows_all += prev_p[prev_p["subject"] == s].to_dict("records")
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
        print(f"[resume] {len(todo)} to run: {todo}", flush=True)

    ds = _dataset(spec)
    for subj in todo:
        print(f"\n=== Subject {subj} ({todo.index(subj) + 1}/{len(todo)})"
              f"{'  [gate]' if subj in gate else ''} ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        X_tr, y_tr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        X_te, y_te = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        P.check_labels(y_tr, y_te, spec)
        covs_tr = Covariances(estimator=P.COV_ESTIMATOR).transform(X_tr)
        covs_te = Covariances(estimator=P.COV_ESTIMATOR).transform(X_te)

        rows, perm_rows, nulls, kappa_A_full, y_cal_perm, y_eval = _cal_subject_core(
            subj, covs_tr, y_tr, covs_te, y_te, subj in gate, n_jobs, n_perm,
            ctx=f"{spec.key}/S{subj}")

        # self-check 2 (1e-9 ABSOLUTE, as in 3h): method A on the full test session must
        # reproduce phase 3's plain MDM kappa, i.e. the loading path has not changed.
        if subj in ref_plain.index:
            drift = abs(kappa_A_full - float(ref_plain.loc[subj]))
            if drift > 1e-9:
                raise SystemExit(
                    f"SELF-CHECK FAILED for S{subj}: method A on the full test session "
                    f"{kappa_A_full:.12f} != phase3_comparison {float(ref_plain.loc[subj]):.12f} "
                    f"(drift {drift:.2e}). Loading path changed; do not use these numbers.")
        else:
            print(f"  [warn] S{subj} not in phase3_comparison.csv; drift check skipped.", flush=True)

        if nulls is not None:
            np.savez_compressed(
                null_file(subj), null_B=nulls["B_rc_cal"], null_C=nulls["C_rc_pool"],
                null_D=nulls["D_target_only"], y_tr=y_tr, y_cal=y_cal_perm, y_eval=y_eval,
                k=CAL_PERM_K, n_perm=n_perm, seed_base=P.SEED)

        curve_rows += rows
        perm_rows_all += perm_rows
        pd.DataFrame(curve_rows, columns=list(CAL_CURVE_COLS)).sort_values(
            ["subject", "k", "method"]).to_csv(curve_path, index=False)
        pd.DataFrame(perm_rows_all, columns=list(CAL_PERM_COLS)).sort_values(
            ["subject", "method"]).to_csv(perm_path, index=False)

        wide = pd.DataFrame(rows).pivot(index="k", columns="method", values="kappa")
        print(wide[list(CAL_METHODS)].round(3).to_string(), flush=True)
        for r in perm_rows:
            print(f"  perm k={r['k']} {r['method']:14s} kappa={r['observed_kappa']:+.3f} "
                  f"p={r['p_value']:.4f}", flush=True)
        print(f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)

    curve = pd.DataFrame(curve_rows, columns=list(CAL_CURVE_COLS)).sort_values(["subject", "k", "method"])
    perm = pd.DataFrame(perm_rows_all, columns=list(CAL_PERM_COLS)).sort_values(["subject", "method"])
    curve.to_csv(curve_path, index=False)
    perm.to_csv(perm_path, index=False)
    print(f"\nwrote {curve_path}\nwrote {perm_path}")
    if len(perm):
        print(perm.round(4).to_string(index=False))
        print(f"\ngate-set Bonferroni alpha (subjects only) = .05/{len(gate)} = "
              f"{P.bonferroni_alpha(len(gate)):.5f}. Corrections over the decoder family are "
              f"applied in the merge step, not here.")
    print("\nNOTE: in B and C the test session is recentred by the mean of the CALIBRATION block "
          "only (causal), unlike 3i/3j which used all test trials (transductive).")
    return curve


# ---------------------------------------------------------------------------
# phase 3n -- Ivanov et al. InterTrialVar / InterTaskDiff via MindScoPy (R9 section 2)
# ---------------------------------------------------------------------------
# Pinned before running (docs/R9_code_plan.md section 2):
IVN_WIN_TMIN, IVN_WIN_TMAX = 0.5, 4.0     # seconds after cue
IVN_EPOCH_SEC = 2.0                       # sub-window length
IVN_STRIDE_CLUST_SEC = 1.0                # stride for clustering   -> 2 sub-windows per trial
IVN_STRIDE_TRAJ_SEC = 0.5                 # stride for trajectories -> 4 sub-windows per trial
IVN_N_CLUST_EP, IVN_N_TRAJ_EP = 2, 4
IVN_KRANGE = tuple(range(3, 10))
IVN_COV_ESTIMATOR = P.COV_ESTIMATOR       # 'oas', as in every other phase. The MindScoPy reference uses
                                          # the sample covariance, which is not positive definite for
                                          # Lee2019 S27 (crash 2026-11-16); changed for ALL subjects.
IVN_COLS = ("subject", "seed", "inter_trial_var", "inter_task_diff", "k_selected", "k_fallback")


def _ivn_import():
    """Import MindScoPy from a local clone (it has no installer). Returns (ms, epoch,
    apply_rebias_to_groups, ScaledTangentSpace, commit)."""
    root = Path(os.environ.get("MINDSCOPY_DIR", str(Path.home() / "third_party" / "MindScoPy")))
    if not (root / "mindscopy" / "__init__.py").exists():
        raise SystemExit(f"MindScoPy not found at {root}. Clone it there or set MINDSCOPY_DIR.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import mindscopy as ms
    from mindscopy.preprocessing.misc import epoch as ms_epoch
    from mindscopy.preprocessing.rebias import apply_rebias_to_groups
    from mindscopy.preprocessing.feature_extraction import ScaledTangentSpace
    commit = "unknown"
    try:
        head = (root / ".git" / "HEAD").read_text().strip()
        commit = ((root / ".git" / head[5:]).read_text().strip() if head.startswith("ref: ") else head)
    except OSError:
        pass
    return ms, ms_epoch, apply_rebias_to_groups, ScaledTangentSpace, commit


def _ivn_extract_window(raw):
    """Same steps as P.epoch_band (filter at the native rate, epoch, then resample) with the
    window moved to IVN_WIN_TMIN..IVN_WIN_TMAX. Returns (X, y, sfreq)."""
    import mne
    r = raw.copy().filter(P.FMIN, P.FMAX, fir_design="firwin", verbose=False)
    events, _src = P.raw_events(r)
    ep = mne.Epochs(r, events, event_id=None, tmin=IVN_WIN_TMIN, tmax=IVN_WIN_TMAX,
                    baseline=None, preload=True, picks="eeg", verbose=False)
    if abs(ep.info["sfreq"] - P.RESAMPLE_HZ) > 1e-9:
        ep = ep.resample(P.RESAMPLE_HZ, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1], float(ep.info["sfreq"])


def _ivn_features(X, sfreq, ms_epoch, apply_rebias_to_groups, ScaledTangentSpace, ctx=""):
    """Everything that does NOT depend on the seed: sub-windows -> covariances -> rebias ->
    scaled tangent space. Mirrors trajectory_variance_analysis.py with ONE group (one session).

    Returns (F_clust, F_traj) with shapes (trial, 2, feat) and (trial, 4, feat).
    """
    import warnings
    from pyriemann.utils.covariance import covariances
    from pyriemann.utils.mean import mean_covariance

    n_trials, n_chans, n_samples = X.shape
    n_epoch = int(round(IVN_EPOCH_SEC * sfreq))
    X_clust = ms_epoch(X, n_epoch, int(round(IVN_STRIDE_CLUST_SEC * sfreq)))
    X_traj = ms_epoch(X, n_epoch, int(round(IVN_STRIDE_TRAJ_SEC * sfreq)))
    n_clust_ep, n_traj_ep = X_clust.shape[1], X_traj.shape[1]
    # self-check 2: sub-window counts
    if (n_clust_ep, n_traj_ep) != (IVN_N_CLUST_EP, IVN_N_TRAJ_EP):
        raise SystemExit(
            f"SELF-CHECK 2 FAILED ({ctx}): sub-windows per trial clust={n_clust_ep}, "
            f"traj={n_traj_ep}; expected {IVN_N_CLUST_EP} and {IVN_N_TRAJ_EP} "
            f"(n_samples={n_samples}, sfreq={sfreq}).")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        # Reference script: the group mean comes from the FULL-TRIAL covariances and the SAME
        # mean rebiases both sub-window sets.
        group_mean = mean_covariance(covariances(X, estimator=IVN_COV_ESTIMATOR))
        group_means = group_mean[np.newaxis]
        C_clust = covariances(X_clust.reshape(-1, n_chans, n_epoch), estimator=IVN_COV_ESTIMATOR)
        C_traj = covariances(X_traj.reshape(-1, n_chans, n_epoch), estimator=IVN_COV_ESTIMATOR)
        C_clust = apply_rebias_to_groups(C_clust, np.zeros(len(C_clust), dtype=int), group_means)
        C_traj = apply_rebias_to_groups(C_traj, np.zeros(len(C_traj), dtype=int), group_means)
        # tangent space is fitted on the clustering covariances only, as in the reference
        feat = ScaledTangentSpace().fit(C_clust)
        F_clust = feat.transform(C_clust).reshape(n_trials, n_clust_ep, -1)
        F_traj = feat.transform(C_traj).reshape(n_trials, n_traj_ep, -1)
    for w in caught:
        if "converg" in str(w.message).lower():
            raise SystemExit(f"Riemannian mean did not converge ({ctx}): {w.message}")
    return F_clust, F_traj


def _ivn_one_seed(F_clust, F_traj, y, seed, ms):
    """Clustering -> subspace -> trajectories -> metrics for one seed.

    MindScoPy builds KMeans without random_state, so the global NumPy RNG is the only lever
    (the reference script does np.random.seed(42) for the same reason)."""
    import warnings
    np.random.seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sub = ms.SubspaceTrajectoryModel(krange=IVN_KRANGE).fit(F_clust, y=y)
    k_fallback = any("selection threshold" in str(w.message) for w in caught)

    T_all = ms.Trajectory(sub).fit(F_traj, y=y)
    itv_by_class, itd_by_class = [], []
    for c in np.unique(y):
        mask = (y == c)
        T_c = ms.Trajectory(sub).fit(F_traj[mask], y=y[mask])
        itv_by_class.append(np.mean(T_c.inter_trial_var(T_all)))
        itd_by_class.append(np.mean(T_c.inter_task_diff(T_all)))
    return dict(inter_trial_var=float(np.mean(itv_by_class)),
                inter_task_diff=float(np.mean(itd_by_class)),
                k_selected=int(sub.n_clusters), k_fallback=bool(k_fallback))


def phase3n(spec, subjects, out_dir, n_seeds=5, force=False):
    """Ivanov's InterTrialVar and InterTaskDiff on the TRAINING session (as classDis in phase 2).
    Responds to a peer-review request ("does the conclusion depend on classDis?"). RESUMABLE.

    Deviation from the reference script (must be stated in the manuscript): no peak rejection
    and no Riemannian-potato rejection; every trial is kept, as in every other phase.

    Output: out_dir/phase3n_ivanov_metrics.csv  (one row per subject x seed)

    Self-checks (fail hard):
      1. same (subject, seed) twice -> bit-identical metrics (first subject of the run);
      2. sub-windows per trial: 2 for clustering (stride 1.0 s), 4 for trajectories (0.5 s);
      3. the 0.5-4.0 s epochs are the same trials, in the same order, as P.epoch_band's.
    """
    ms, ms_epoch, apply_rebias_to_groups, ScaledTangentSpace, commit = _ivn_import()
    print(f"MindScoPy commit {commit}; covariance estimator {IVN_COV_ESTIMATOR}")
    print(f"  window {IVN_WIN_TMIN}-{IVN_WIN_TMAX} s; sub-window {IVN_EPOCH_SEC} s; strides "
          f"{IVN_STRIDE_CLUST_SEC} s (clustering) / {IVN_STRIDE_TRAJ_SEC} s (trajectory); "
          f"krange {IVN_KRANGE[0]}-{IVN_KRANGE[-1]}; seeds 0-{n_seeds - 1}; no trial rejection")

    ds = _dataset(spec)
    csv_path = Path(out_dir) / "phase3n_ivanov_metrics.csv"

    rows, done = [], set()
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path)
        for s_ in sorted(set(int(x) for x in prev["subject"].unique())):
            sub_rows = prev[prev["subject"] == s_]
            if sorted(sub_rows["seed"].tolist()) == list(range(n_seeds)):
                done.add(s_)
                rows += sub_rows.to_dict("records")      # incomplete subjects are dropped and redone
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
    if not todo:
        print("[resume] nothing to do. Pass --force to recompute.", flush=True)
        return pd.DataFrame(rows, columns=list(IVN_COLS))

    for n_done, subj in enumerate(todo):
        print(f"\n=== Subject {subj} ({n_done + 1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        X, y, sfreq = _ivn_extract_window(d["raw_tr"])
        # self-check 3: same trial set as the one classDis was computed on
        _X_ref, y_ref = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        if len(y) != len(y_ref) or not np.array_equal(y, y_ref):
            raise SystemExit(
                f"SELF-CHECK 3 FAILED for S{subj}: {len(y)} trials in the {IVN_WIN_TMIN}-"
                f"{IVN_WIN_TMAX} s window vs {len(y_ref)} in P.epoch_band (labels equal: "
                f"{len(y) == len(y_ref) and bool(np.array_equal(y, y_ref))}). The longer window "
                f"dropped or reordered trials.")
        P.check_labels(y, y_ref, spec)
        print(f"  X {X.shape}  classes {np.unique(y).tolist()}  sfreq {sfreq:g}", flush=True)

        F_clust, F_traj = _ivn_features(X, sfreq, ms_epoch, apply_rebias_to_groups,
                                        ScaledTangentSpace, ctx=f"{spec.key}/S{subj}")

        if n_done == 0:      # self-check 1
            a = _ivn_one_seed(F_clust, F_traj, y, 0, ms)
            b = _ivn_one_seed(F_clust, F_traj, y, 0, ms)
            # identical up to floating-point summation order (threaded BLAS/KMeans reductions differ
            # in the last bits between calls; first seen on 2a S1, |diff| ~1e-16). The seed controls
            # the draw iff k is equal and the metrics agree to 1e-9.
            if a['k_selected'] != b['k_selected'] or any(
                    abs(a[key] - b[key]) > 1e-9 for key in ('inter_trial_var', 'inter_task_diff')):
                raise SystemExit(f"SELF-CHECK 1 FAILED for S{subj} seed 0: first {a}, second {b}. "
                                 f"np.random.seed is not controlling the KMeans draw.")
            print("  self-check 1 (seed determinism): PASS", flush=True)

        for seed in range(n_seeds):
            m = _ivn_one_seed(F_clust, F_traj, y, seed, ms)
            rows.append(dict(subject=subj, seed=seed, **m))
            print(f"    seed {seed}: itv={m['inter_trial_var']:.6f}  itd={m['inter_task_diff']:.6f}  "
                  f"k={m['k_selected']}{'  (fallback: no k met the threshold)' if m['k_fallback'] else ''}",
                  flush=True)

        pd.DataFrame(rows, columns=list(IVN_COLS)).sort_values(
            ["subject", "seed"]).to_csv(csv_path, index=False)
        print(f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)

    df = pd.DataFrame(rows, columns=list(IVN_COLS)).sort_values(["subject", "seed"])
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}  ({len(df)} rows)")
    agg = df.groupby("subject").agg(
        itv_mean=("inter_trial_var", "mean"), itv_min=("inter_trial_var", "min"),
        itv_max=("inter_trial_var", "max"), itd_mean=("inter_task_diff", "mean"),
        itd_min=("inter_task_diff", "min"), itd_max=("inter_task_diff", "max"),
        k_min=("k_selected", "min"), k_max=("k_selected", "max"),
        n_fallback=("k_fallback", "sum")).round(5)
    print(f"\nper-subject summary ({n_seeds} seeds):")
    print(agg.to_string())
    return df


# ---------------------------------------------------------------------------
# phase 3o -- Kojima & Lotte between-trial variability via Nearby (R9 section 3)
# ---------------------------------------------------------------------------
# Pinned before running (docs/R9_code_plan.md section 3):
KJ_TMIN, KJ_TMAX = -2.0, 4.0              # analysed span: baseline start .. metric end
KJ_PAD = 0.5                              # half of the 1 s multitaper window at 8 Hz: the epoch is cut
                                          # at KJ_TMIN - KJ_PAD .. KJ_TMAX + KJ_PAD so no TFR value inside
                                          # the analysed span is computed from zero-padding
KJ_PREV_TASK_S = 4.0                      # previous trial's task lasts until its cue + 4 s
KJ_FILTER = (1.0, 45.0)
KJ_RESAMPLE_HZ = 128.0
KJ_TFR_FREQS = np.arange(8, 31)           # 8..30 Hz, 1 Hz steps; n_cycles = freqs -> 1 s windows
KJ_TFR_TB = 4.0                           # time-bandwidth 4 -> 3 tapers
KJ_TFR_DECIM = 2
KJ_M_TMIN, KJ_M_TMAX = 0.5, 4.0           # metric window
KJ_M_FMIN, KJ_M_FMAX = 8.0, 30.0
KJ_BASELINE = (-2.0, 0.0)                 # Nearby applies percent change for TFR input
KJ_CHANNEL_FOR_CLASS = {"left_hand": "C4", "right_hand": "C3"}     # temporal metric
KJ_FREQ_CHANNELS = ("C3", "C4")                                    # frequency metric
KJ_AUTHORS_EXCLUDED = {"lee2019_mi": (12, 34, 47)}   # dropped by Kojima & Lotte; comparison printout only
KJ_COLS = ("subject", "btw_trial_spatial", "btw_trial_temporal", "btw_trial_frequency",
           "n_trials", "min_gap_s")


def _kj_epochs(raw):
    """1-45 Hz at the native rate, epoch -2.5..4.5 s on the trial markers, resample to 128 Hz.
    Same marker source and channel picks as P.epoch_band. Returns (epochs, y, min_gap_s)."""
    import mne
    r = raw.copy().filter(KJ_FILTER[0], KJ_FILTER[1], fir_design="firwin", verbose=False)
    events, _src = P.raw_events(r)
    # cue-to-cue gap from the RAW sample indices and the RAW rate (Epochs.resample leaves
    # epochs.events in original samples, so it must not be divided by the new rate)
    onsets = np.sort(events[:, 0]) / float(r.info["sfreq"])
    min_gap = float(np.diff(onsets).min()) if len(onsets) > 1 else float("inf")
    ep = mne.Epochs(r, events, event_id=None, tmin=KJ_TMIN - KJ_PAD, tmax=KJ_TMAX + KJ_PAD, baseline=None,
                    preload=True, picks="eeg", verbose=False)
    ep = ep.resample(KJ_RESAMPLE_HZ, verbose=False)
    return ep, ep.events[:, -1], min_gap


def _kj_metrics(ep, y, class_names, do_temporal_freq):
    """Per-class multitaper TFR -> Nearby metrics -> mean over classes.
    class_names[i] is the name of integer code i+1 (DatasetSpec.class_names)."""
    import nearby
    kw = dict(tmin=KJ_M_TMIN, tmax=KJ_M_TMAX, fmin=KJ_M_FMIN, fmax=KJ_M_FMAX, baseline=KJ_BASELINE)
    spatial, temporal, frequency = [], [], []
    for c in np.unique(y):
        if not 1 <= int(c) <= len(class_names):
            raise SystemExit(f"label code {c} has no entry in class_names {class_names}")
        cname = class_names[int(c) - 1]
        tfr = ep[y == c].compute_tfr(
            method="multitaper", freqs=KJ_TFR_FREQS, n_cycles=KJ_TFR_FREQS * 1.0,
            time_bandwidth=KJ_TFR_TB, decim=KJ_TFR_DECIM, average=False, verbose=False)
        spatial.append(float(nearby.metrics.between_trial_spatial(tfr, **kw)))
        if do_temporal_freq:
            temporal.append(float(nearby.metrics.between_trial_temporal(
                tfr, picks=KJ_CHANNEL_FOR_CLASS[cname], **kw)))
            frequency.append(float(np.mean([
                nearby.metrics.between_trial_frequency(tfr, picks=ch, **kw)
                for ch in KJ_FREQ_CHANNELS])))
        del tfr
    return dict(
        btw_trial_spatial=float(np.mean(spatial)),
        btw_trial_temporal=float(np.mean(temporal)) if do_temporal_freq else np.nan,
        btw_trial_frequency=float(np.mean(frequency)) if do_temporal_freq else np.nan)


def phase3o(spec, subjects, out_dir, force=False):
    """Kojima & Lotte between-trial variability on the TRAINING session. Responds to a peer-review request
    ("does the conclusion depend on classDis?"). RESUMABLE.

    Spatial: every dataset (all EEG channels). Temporal and frequency: only where the class set
    is exactly {left_hand, right_hand}, because their definition is "left hand -> C4, right
    hand -> C3" (so Lee2019; not BNCI2015-001 = right hand vs feet, not 2a = four classes).

    Output: out_dir/phase3o_kojima_metrics.csv

    Self-checks (fail hard):
      1. minimum cue-to-cue gap >= KJ_PREV_TASK_S + KJ_PAD - KJ_TMIN (6.5 s): no sample that
         enters the baseline's TFR comes from the previous trial's task period;
      2. the padded epochs are the same trials, in the same order, as P.epoch_band's.
    Flag (printed, no abort): sign of the Spearman correlation with within-session kappa.
    """
    from scipy.stats import spearmanr

    do_tf = set(spec.class_names) == set(KJ_CHANNEL_FOR_CLASS)
    print(f"  filter {KJ_FILTER[0]:g}-{KJ_FILTER[1]:g} Hz; epoch {KJ_TMIN - KJ_PAD:g}..{KJ_TMAX + KJ_PAD:g} s; "
          f"{KJ_RESAMPLE_HZ:g} Hz; multitaper {KJ_TFR_FREQS[0]}-{KJ_TFR_FREQS[-1]} Hz, 1 s windows, "
          f"time-bandwidth {KJ_TFR_TB:g}, decim {KJ_TFR_DECIM}; metric window {KJ_M_TMIN:g}-{KJ_M_TMAX:g} s, "
          f"baseline {KJ_BASELINE}; temporal/frequency: {'yes' if do_tf else 'no (class set ' + str(spec.class_names) + ')'}")

    ds = _dataset(spec)
    csv_path = Path(out_dir) / "phase3o_kojima_metrics.csv"
    rows, done = [], set()
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        done = set(int(s) for s in prev["subject"].unique())
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)

    for n_done, subj in enumerate(todo):
        print(f"\n=== Subject {subj} ({n_done + 1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        d = _prepare(spec, subj, ds)
        ep, y, min_gap = _kj_epochs(d["raw_tr"])

        need = KJ_PREV_TASK_S + KJ_PAD - KJ_TMIN
        if min_gap < need:
            raise SystemExit(
                f"SELF-CHECK 1 FAILED for S{subj}: minimum cue-to-cue gap {min_gap:.3f} s < {need:.1f} s. "
                f"The {KJ_TMIN:g}..0 s baseline's TFR reaches into the previous trial's task period.")
        _X_ref, y_ref = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        if len(y) != len(y_ref) or not np.array_equal(y, y_ref):
            raise SystemExit(
                f"SELF-CHECK 2 FAILED for S{subj}: {len(y)} trials in the padded epochs "
                f"epochs vs {len(y_ref)} in P.epoch_band. The longer window dropped or reordered trials.")
        if do_tf:
            missing = [ch for ch in KJ_FREQ_CHANNELS if ch not in ep.ch_names]
            if missing:
                raise SystemExit(f"S{subj}: channel(s) {missing} not in the data; temporal/frequency undefined.")
        print(f"  {len(y)} trials, {len(ep.ch_names)} channels, {len(ep.times)} samples at "
              f"{ep.info['sfreq']:g} Hz; min cue-to-cue gap {min_gap:.2f} s (need >= {need:.1f})", flush=True)

        m = _kj_metrics(ep, y, spec.class_names, do_tf)
        rows.append(dict(subject=subj, **m, n_trials=int(len(y)), min_gap_s=min_gap))
        pd.DataFrame(rows, columns=list(KJ_COLS)).sort_values("subject").to_csv(csv_path, index=False)
        print(f"  spatial={m['btw_trial_spatial']:.5f}  temporal={m['btw_trial_temporal']:.5f}  "
              f"frequency={m['btw_trial_frequency']:.5f}   [{(time.time() - t0) / 60:.1f} min]", flush=True)

    df = pd.DataFrame(rows, columns=list(KJ_COLS)).sort_values("subject")
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}  ({len(df)} rows)")

    # Sign flag. Kojima & Lotte report negative correlations with within-session accuracy.
    # This is printed, not enforced: a positive sign is a reason to audit picks and parameters
    # once, not a licence to change them until the sign flips.
    p3gf = Path(out_dir) / "phase3g_within_session.csv"
    if len(df) >= 5 and p3gf.exists():
        within = pd.read_csv(p3gf).set_index("subject")[["cv_kappa_csp", "cv_kappa_mdm"]]
        merged = df.set_index("subject").join(within, how="inner")
        versions = [("all subjects", merged)]
        excl = KJ_AUTHORS_EXCLUDED.get(spec.key, ())
        if excl:
            versions.append((f"without S{', S'.join(str(s) for s in excl)} (dropped by Kojima & Lotte)",
                             merged.drop(index=[s for s in excl if s in merged.index])))
        for label, mm in versions:
            print(f"\nSpearman rho with within-session CV kappa (training session, phase 3g), {label}, n = {len(mm)}:")
            for col in ("btw_trial_spatial", "btw_trial_temporal", "btw_trial_frequency"):
                if mm[col].notna().sum() < 5:
                    continue
                r_csp = spearmanr(mm[col], mm["cv_kappa_csp"])
                r_mdm = spearmanr(mm[col], mm["cv_kappa_mdm"])
                flag = "" if r_csp.statistic < 0 else "   <-- SIGN FLAG (expected negative)"
                print(f"  {col:20s} vs CSP {r_csp.statistic:+.3f} (p {r_csp.pvalue:.4f})   "
                      f"vs MDM {r_mdm.statistic:+.3f} (p {r_mdm.pvalue:.4f}){flag}")
    else:
        print("  [note] sign flag skipped (fewer than 5 subjects or phase3g_within_session.csv absent).")
    return df


# ---------------------------------------------------------------------------
# phase 3p -- deep baselines: ShallowFBCSPNet and EEGNet via braindecode (R9 section 4)
# ---------------------------------------------------------------------------
# Pinned before running (docs/R9_code_plan.md section 4; training settings from the MOABB
# benchmark paper, arXiv 2404.15319 sec. 4.3; no per-dataset tuning, sec. 5.1):
DL_MODELS = ("ShallowFBCSPNet", "EEGNet")
DL_SFREQ = {"ShallowFBCSPNet": 250.0, "EEGNet": 128.0}   # EEGNet's kernels are sized for 128 Hz
DL_SCALE = 1e6                       # volts -> microvolts; a unit conversion, estimates nothing
DL_LR, DL_BATCH, DL_MAX_EPOCHS, DL_PATIENCE = 1e-3, 64, 300, 75
DL_VALID_FRAC, DL_VALID_SEED = 0.2, 42
DL_EEGNET_FINAL_LAYER_WITH_CONSTRAINT = True   # flattened linear + max-norm .25 (Lawhern 2018)
DL_CONTROL_N_SD = 3.0                # control thresholds: 3 chance SDs of kappa
DL_NEG_N_LABELINGS = 10              # no-information labelings in the negative control (2026-11-16)
# Training protocols (R9, 2026-11-16). The positive control on BNCI S2 showed EEGNet fails under patience-75
# early stopping (kappa .000 with either final layer; passes without it). Hypothesis: BatchNorm running stats
# (EEGNet momentum .01) lag the weights. A is PRIMARY (2026-11-16, before any target-subject run);
# B is the sensitivity analysis. Both keep the 20% validation split, so both models see the same 80%.
DL_PROTOCOLS = {
    "A": dict(early_stopping=False, eegnet_bn_momentum=None),   # fixed DL_MAX_EPOCHS, both models
    "B": dict(early_stopping=True, eegnet_bn_momentum=0.1),     # patience 75; EEGNet BN momentum = Shallow's
}
DL_COLS = ("subject", "model", "seed", "kappa", "n_epochs_trained")


def _dl_resample(X, sfreq_in, sfreq_out):
    """float32 copy of X at sfreq_out (mne.filter.resample, as in notes/probe_rev_env.py)."""
    if abs(sfreq_in - sfreq_out) < 1e-9:
        return np.ascontiguousarray(X, dtype=np.float32)
    import mne
    out = mne.filter.resample(np.asarray(X, dtype=np.float64), up=float(sfreq_out),
                              down=float(sfreq_in), axis=-1, verbose=False)
    return np.ascontiguousarray(out, dtype=np.float32)


def _dl_fit_predict(model_name, X_train, y_train, X_test, seed, max_epochs=DL_MAX_EPOCHS, protocol="A"):
    """One fit. The test session is only ever passed to predict(). Returns (pred, n_epochs),
    pred in the ORIGINAL label codes."""
    import torch
    from braindecode import EEGClassifier
    from braindecode.models import ShallowFBCSPNet, EEGNet
    from braindecode.util import set_random_seeds
    from skorch.callbacks import EarlyStopping
    from skorch.dataset import ValidSplit
    from sklearn.preprocessing import LabelEncoder

    n_fit = int(len(y_train) - np.ceil(DL_VALID_FRAC * len(y_train)))
    if n_fit < DL_BATCH:
        # braindecode's EEGClassifier sets iterator_train__drop_last=True: with fewer fitting
        # trials than one batch, no gradient step is ever taken and the 'trained' model is its
        # random initialisation. Fail instead of returning those predictions.
        raise SystemExit(f"{model_name}: {n_fit} fitting trials < batch {DL_BATCH}; "
                         f"drop_last would skip every training batch.")
    torch.set_num_threads(1)
    set_random_seeds(seed=seed, cuda=False)
    le = LabelEncoder().fit(y_train)
    module_kw = dict(module__n_chans=X_train.shape[1], module__n_outputs=len(le.classes_),
                     module__n_times=X_train.shape[2])
    if model_name == "EEGNet":
        module_kw["module__final_layer_with_constraint"] = DL_EEGNET_FINAL_LAYER_WITH_CONSTRAINT
        if DL_PROTOCOLS[protocol]["eegnet_bn_momentum"] is not None:
            module_kw["module__batch_norm_momentum"] = DL_PROTOCOLS[protocol]["eegnet_bn_momentum"]
    net = EEGClassifier(
        {"ShallowFBCSPNet": ShallowFBCSPNet, "EEGNet": EEGNet}[model_name],
        **module_kw,
        optimizer=torch.optim.Adam, lr=DL_LR, batch_size=DL_BATCH, max_epochs=max_epochs,
        train_split=ValidSplit(DL_VALID_FRAC, stratified=True, random_state=DL_VALID_SEED),
        callbacks=([EarlyStopping(monitor="valid_loss", patience=DL_PATIENCE)]
                   if DL_PROTOCOLS[protocol]["early_stopping"] else []),
        device="cpu", verbose=0)
    # writable copies: joblib hands workers read-only memmaps, which torch warns about
    X_train = np.array(X_train, dtype=np.float32, copy=True)
    X_test = np.array(X_test, dtype=np.float32, copy=True)
    net.fit(X_train, le.transform(y_train).astype(np.int64))
    pred = le.inverse_transform(np.asarray(net.predict(X_test)))
    return pred, int(net.history[-1, "epoch"])


def _dl_orthogonal_labels(y, seed=42):
    """Fake training labels carrying NO class information: inside every true class the fake
    labels are spread (near-)equally over all classes. A plain shuffle is not used because on a
    highly separable subject it leaves a chance imbalance that a decoder can latch onto (the
    bimodal-null effect noted in R9), which would trip a negative control without any leak."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    fake = np.empty_like(y)
    for c in classes:
        idx = rng.permutation(np.flatnonzero(y == c))
        fake[idx] = classes[np.arange(idx.size) % classes.size]
    return fake


def _dl_chance_sd(n_test, n_classes):
    """SD of Cohen's kappa for a class-independent classifier on balanced classes:
    Var(acc) = p(1-p)/n with p = 1/c, kappa = (acc - p)/(1 - p)  ->  SD = 1/sqrt((c-1) n)."""
    return 1.0 / np.sqrt((n_classes - 1) * n_test)


def _dl_load(spec, subj, ds):
    """Preprocessing identical to the other decoders (8-30 Hz, 0.5-2.5 s), scaled to microvolts.
    Returns ({model: (X_train, X_test)}, y_train, y_test)."""
    d = _prepare(spec, subj, ds)
    X_tr, y_tr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
    X_te, y_te = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
    P.check_labels(y_tr, y_te, spec)
    data = {m: (_dl_resample(X_tr * DL_SCALE, P.RESAMPLE_HZ, DL_SFREQ[m]),
                _dl_resample(X_te * DL_SCALE, P.RESAMPLE_HZ, DL_SFREQ[m])) for m in DL_MODELS}
    return data, y_tr, y_te


def _dl_controls(spec, ds, out_dir, n_jobs, protocol="A"):
    """Self-checks 1-3 on the best-decoded subject of this dataset, BEFORE the main loop."""
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    ref = pd.read_csv(Path(out_dir) / "phase3_comparison.csv").set_index("subject")["kappa_mdm"]
    subj = int(ref.idxmax())
    print(f"\n--- protocol {protocol}: controls on S{subj} (highest plain-MDM cross-session kappa in this dataset: "
          f"{float(ref.loc[subj]):.2f}) ---", flush=True)
    data, y_tr, y_te = _dl_load(spec, subj, ds)
    thr = DL_CONTROL_N_SD * _dl_chance_sd(len(y_te), len(np.unique(y_te)))
    # Negative control, revised 2026-11-16 after 2a S1 failed the single-labeling version (Shallow +.130 vs
    # +-.102). The single-fit threshold assumed a no-information fit behaves like an independent coin per test
    # trial; it does not: the 20% validation split is stratified on the FAKE labels, so inside the fitted 80%
    # the fake labels are no longer balanced within each true class, and a decoder on a strongly separable
    # subject picks up that residual by chance, with either sign. Leakage of test labels would shift EVERY
    # no-information fit upward; chance residuals average out. So: DL_NEG_N_LABELINGS independent
    # no-information labelings, and the test is on their MEAN kappa.
    y_fakes = [_dl_orthogonal_labels(y_tr, seed=42 + j) for j in range(DL_NEG_N_LABELINGS)]
    tasks = [(m, "true", None) for m in DL_MODELS for _ in range(2)] + \
            [(m, "fake", j) for m in DL_MODELS for j in range(DL_NEG_N_LABELINGS)]
    out = Parallel(n_jobs=n_jobs)(
        delayed(_dl_fit_predict)(m, data[m][0], y_tr if lab == "true" else y_fakes[j], data[m][1], 0,
                                 protocol=protocol)
        for m, lab, j in tasks)
    res = {}
    for (m, lab, j), (pred, _) in zip(tasks, out):
        res.setdefault((m, lab), []).append(pred)
    for m in DL_MODELS:
        p1, p2 = res[(m, "true")]
        k_pos = float(cohen_kappa_score(y_te, p1))
        k_negs = np.array([cohen_kappa_score(y_te, pf) for pf in res[(m, "fake")]])
        n_l = len(k_negs)
        neg_mean, neg_sd = float(k_negs.mean()), float(k_negs.std(ddof=1))
        neg_thr = max(3.0 * neg_sd, thr) / np.sqrt(n_l)
        if not np.array_equal(p1, p2):
            raise SystemExit(f"SELF-CHECK 3 FAILED ({m}, S{subj}): seed 0 trained twice gives "
                             f"{int((p1 != p2).sum())} different predictions. Training is not deterministic.")
        if not k_pos > thr:
            raise SystemExit(f"SELF-CHECK 1 FAILED ({m}, S{subj}): kappa {k_pos:+.3f} is not above "
                             f"{thr:.3f} (= {DL_CONTROL_N_SD:g} chance SDs) on a subject MDM decodes at "
                             f"{float(ref.loc[subj]):.2f}. The training loop is broken.")
        print(f"  {m:16s} no-information labelings: " + " ".join(f"{k:+.3f}" for k in k_negs)
              + f"  mean {neg_mean:+.3f} sd {neg_sd:.3f}", flush=True)
        if abs(neg_mean) > neg_thr:
            raise SystemExit(f"SELF-CHECK 2 FAILED ({m}, S{subj}): mean kappa over {n_l} no-information "
                             f"labelings {neg_mean:+.3f}, outside +-{neg_thr:.3f}. Leakage or label mismatch.")
        print(f"  {m:16s} positive {k_pos:+.3f} (> {thr:.3f})  negative mean {neg_mean:+.3f} "
              f"(within +-{neg_thr:.3f})  same seed twice: identical  PASS", flush=True)


def phase3p(spec, subjects, out_dir, nulls_dir, n_jobs=-1, n_seeds=5, force=False, protocol="A", controls_only=False):
    """Deep baselines, cross-session kappa for every subject x 2 models x n_seeds. RESUMABLE.
    Responds to a peer-review request for recent decoders.

    Outputs:
      out_dir/phase3p_deep_baseline_{protocol}.csv subject, model, seed, kappa, n_epochs_trained
      nulls_dir/preds_3p_{protocol}_S{subj}.npz    y_test and every (model, seed) prediction vector,
                                                   so the test-label permutation test (Rule 2) needs
                                                   no retraining

    Self-checks (fail hard, run first, on the best-decoded subject, both models):
      1. positive control: kappa above 3 chance SDs;
      2. negative control: training labels with no class information -> |kappa| within 3 chance SDs;
      3. same seed trained twice -> identical predictions.
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import cohen_kappa_score
    import braindecode
    import torch

    print(f"braindecode {braindecode.__version__}, torch {torch.__version__}; "
          f"Adam lr {DL_LR:g}, batch {DL_BATCH}, max {DL_MAX_EPOCHS} epochs, patience {DL_PATIENCE}, "
          f"valid {DL_VALID_FRAC:g} (seed {DL_VALID_SEED}); seeds 0-{n_seeds - 1}; "
          f"EEGNet final_layer_with_constraint={DL_EEGNET_FINAL_LAYER_WITH_CONSTRAINT}")
    p3f = Path(out_dir) / "phase3_comparison.csv"
    if not p3f.exists():
        raise SystemExit(f"FAIL: {p3f} not found. Phase 3p needs phase 3 first.")
    Path(nulls_dir).mkdir(parents=True, exist_ok=True)
    if protocol not in DL_PROTOCOLS:
        raise SystemExit(f"unknown protocol {protocol}; choose from {sorted(DL_PROTOCOLS)}")
    print(f"protocol {protocol}{' (PRIMARY)' if protocol == 'A' else ' (sensitivity)'}: {DL_PROTOCOLS[protocol]}")
    csv_path = Path(out_dir) / f"phase3p_deep_baseline_{protocol}.csv"
    if controls_only:
        _dl_controls(spec, _dataset(spec), out_dir, n_jobs, protocol)
        print("controls only: done")
        return None
    n_expected = len(DL_MODELS) * n_seeds

    def pred_file(s):
        return Path(nulls_dir) / f"preds_3p_{protocol}_S{s}.npz"

    rows, done = [], set()
    if csv_path.exists() and not force:
        prev = pd.read_csv(csv_path)
        for s_ in sorted(set(int(x) for x in prev["subject"].unique())):
            sub_rows = prev[prev["subject"] == s_]
            if len(sub_rows) == n_expected and pred_file(s_).exists():
                done.add(s_)
                rows += sub_rows.to_dict("records")       # incomplete subjects are dropped and redone
    todo = [s for s in subjects if s not in done]
    if done:
        print(f"[resume] {len(done)} subject(s) already complete: {sorted(done)}", flush=True)
    if not todo:
        print("[resume] nothing to do. Pass --force to recompute.", flush=True)
        return pd.DataFrame(rows, columns=list(DL_COLS))

    ds = _dataset(spec)
    _dl_controls(spec, ds, out_dir, n_jobs, protocol)

    t_start = time.time()
    for n_done, subj in enumerate(todo):
        print(f"\n=== Subject {subj} ({n_done + 1}/{len(todo)}) ===", flush=True)
        t0 = time.time()
        data, y_tr, y_te = _dl_load(spec, subj, ds)
        tasks = [(m, seed) for m in DL_MODELS for seed in range(n_seeds)]
        out = Parallel(n_jobs=n_jobs)(
            delayed(_dl_fit_predict)(m, data[m][0], y_tr, data[m][1], seed, protocol=protocol)
            for m, seed in tasks)
        preds = {}
        for (m, seed), (pred, n_ep) in zip(tasks, out):
            kappa = float(cohen_kappa_score(y_te, pred))
            rows.append(dict(subject=subj, model=m, seed=seed, kappa=kappa, n_epochs_trained=n_ep))
            preds[f"{m}_s{seed}"] = pred
        np.savez_compressed(pred_file(subj), y_test=y_te, **preds)
        pd.DataFrame(rows, columns=list(DL_COLS)).sort_values(
            ["subject", "model", "seed"]).to_csv(csv_path, index=False)
        for m in DL_MODELS:
            ks = [r["kappa"] for r in rows if r["subject"] == subj and r["model"] == m]
            eps = [r["n_epochs_trained"] for r in rows if r["subject"] == subj and r["model"] == m]
            print(f"    {m:16s} kappa " + " ".join(f"{k:+.3f}" for k in ks)
                  + f"   mean {np.mean(ks):+.3f}   epochs {min(eps)}-{max(eps)}", flush=True)
        left = len(todo) - n_done - 1
        print(f"  [{(time.time() - t0) / 60:.1f} min; {left} left, about "
              f"{(time.time() - t_start) / (n_done + 1) * left / 3600:.1f} h]", flush=True)

    df = pd.DataFrame(rows, columns=list(DL_COLS)).sort_values(["subject", "model", "seed"])
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}  ({len(df)} rows)")
    agg = df.groupby(["subject", "model"])["kappa"].agg(["mean", "min", "max"]).unstack("model").round(3)
    print(f"\nper-subject kappa over {n_seeds} seeds:")
    print(agg.to_string())
    return df


def phase3q(spec, subjects, out_dir, n_jobs=-1):
    """
    Within-session 5-fold CV on the TEST session (raw_te). Phase 3g's CV, unchanged,
    applied to the other session. Question: is any Step-2 "transfer failure" a subject
    whose session 2 does not decode even within itself?
    Pre-registered 2026-11-16 (docs/revision_notes.md); spec docs/R9_code_plan.md section 6.
    No permutation test, no merge. Self-check: the same code on raw_tr reproduces phase 3g
    cv_kappa_csp / cv_kappa_mdm for the first subject to 1e-9.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import cohen_kappa_score, make_scorer
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from mne.decoding import CSP
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM

    kappa_scorer = make_scorer(cohen_kappa_score)

    # The self-check compares against phase 3g's stored numbers, so phase 3g
    # must have run first. Checked before any subject is processed.
    p3gf = Path(out_dir) / "phase3g_within_session.csv"
    if not p3gf.exists():
        raise SystemExit(
            f"FAIL: {p3gf} not found. Phase 3q self-checks against phase 3g's "
            f"stored CV numbers, so phase 3g must run first:\n"
            f"    python run_phase.py --phase 3g --dataset {spec.key}\n"
            f"Checked before any subject is processed, so nothing has been wasted.")
    p3g_ref = pd.read_csv(p3gf).set_index("subject")

    ds = _dataset(spec)
    verify_subj = subjects[0]
    if verify_subj not in p3g_ref.index:
        raise SystemExit(
            f"FAIL: S{verify_subj} is not in {p3gf}. The self-check needs phase "
            f"3g's stored CV for the first subject; run phase 3g on it first.")

    rows = []
    for subj in subjects:
        d = _prepare(spec, subj, ds)
        X, y = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)      # TEST session only
        Cov = Covariances(estimator=P.COV_ESTIMATOR).transform(X)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

        pipe = Pipeline([("csp", CSP(n_components=P.N_CSP_SINGLE, reg=None, log=True)),
                         ("lda", LinearDiscriminantAnalysis())])
        s_csp = cross_val_score(pipe, X, y, scoring=kappa_scorer, cv=cv, n_jobs=n_jobs)
        s_mdm = cross_val_score(MDM(), Cov, y, scoring=kappa_scorer, cv=cv, n_jobs=n_jobs)

        # SELF-CHECK, first subject only: the identical code on raw_tr must
        # reproduce phase 3g's stored CV to 1e-9. If it does not, preprocessing
        # has drifted and every number below describes different data from the
        # ones it will be compared against.
        if subj == verify_subj:
            Xv, yv = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
            Covv = Covariances(estimator=P.COV_ESTIMATOR).transform(Xv)
            cvv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            v_csp = cross_val_score(pipe, Xv, yv, scoring=kappa_scorer,
                                    cv=cvv, n_jobs=n_jobs)
            v_mdm = cross_val_score(MDM(), Covv, yv, scoring=kappa_scorer,
                                    cv=cvv, n_jobs=n_jobs)
            for col, got in (("cv_kappa_csp", v_csp.mean()),
                             ("cv_kappa_mdm", v_mdm.mean())):
                ref = float(p3g_ref.loc[verify_subj, col])
                drift = abs(got - ref)
                ok = drift < 1e-9
                print(f"[SELF-CHECK] S{verify_subj} {col}: phase3g={ref:.10f}  "
                      f"recomputed={got:.10f}  -> {'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    raise SystemExit(
                        f"SELF-CHECK FAILED: S{verify_subj} {col} recomputed "
                        f"{got:.10f} vs phase3g_within_session.csv {ref:.10f} "
                        f"(drift {drift:.2e}). Do not use these numbers.")

        rows.append(dict(subject=subj,
                         cvte_kappa_csp=s_csp.mean(), cvte_kappa_csp_sd=s_csp.std(),
                         cvte_kappa_mdm=s_mdm.mean(), cvte_kappa_mdm_sd=s_mdm.std(),
                         n_trials_test=len(y)))
        print(f"S{subj}: within-test CV  CSP+LDA k={s_csp.mean():.4f} "
              f"(sd {s_csp.std():.3f}) | MDM k={s_mdm.mean():.4f}", flush=True)

    out = pd.DataFrame(rows).set_index("subject")
    path = Path(out_dir) / "phase3q_within_test_session.csv"
    out.to_csv(path)
    print(f"\nwrote {path}")
    print(out.round(4).to_string())

    # ---- pre-registered read-out --------------------------------------------
    gate_mask = _gate_mask(p3g_ref)
    gate_subjects = p3g_ref.loc[gate_mask].index.tolist()
    print(f"\ngate subjects (phase 3g: cv_kappa_csp > {GATE_WITHIN:.2f}, "
          f"cross_kappa_csp < {GATE_CROSS:.2f}): {gate_subjects or 'none'}")
    for s_ in [s for s in gate_subjects if s in out.index]:
        k = float(out.loc[s_, "cvte_kappa_csp"])
        if round(k, GATE_ROUND) > GATE_WITHIN:
            print(f"  S{s_}: cvte_kappa_csp = {k:.3f} > {GATE_WITHIN:.2f}  -> "
                  f"session 2 decodable: TRUE TRANSFER FAILURE (label stands)")
        else:
            print(f"  S{s_}: cvte_kappa_csp = {k:.3f} <= {GATE_WITHIN:.2f}  -> "
                  f"session 2 itself not decodable: report as 'session 2 not "
                  f"decodable', not transfer failure")

    # ---- 2x2 by cohort: (session-1 within > .20) x (session-2 within > .20) --
    print("\n2x2 (session-1 within > .20) x (session-2 within > .20), by cohort:")
    tot = dict(n=0, both=0, s1=0, s2=0, neither=0)
    for key in sorted(bci_datasets.REGISTRY):
        sp = bci_datasets.get(key)
        qf = Path(sp.out_dir) / "phase3q_within_test_session.csv"
        gf = Path(sp.out_dir) / "phase3g_within_session.csv"
        if not (qf.exists() and gf.exists()):
            print(f"  {key:16s} (3g/3q not run yet)")
            continue
        g = pd.read_csv(gf).set_index("subject")
        q = pd.read_csv(qf).set_index("subject")
        common = g.index.intersection(q.index)
        s1 = g.loc[common, "cv_kappa_csp"].round(GATE_ROUND) > GATE_WITHIN
        s2 = q.loc[common, "cvte_kappa_csp"].round(GATE_ROUND) > GATE_WITHIN
        n_both = int((s1 & s2).sum())
        n_s1 = int((s1 & ~s2).sum())
        n_s2 = int((~s1 & s2).sum())
        n_nei = int((~s1 & ~s2).sum())
        tot["n"] += len(common)
        tot["both"] += n_both
        tot["s1"] += n_s1
        tot["s2"] += n_s2
        tot["neither"] += n_nei
        print(f"  {key:16s} n={len(common):3d}  both={n_both:3d}  s1-only={n_s1:3d}  "
              f"s2-only={n_s2:3d}  neither={n_nei:3d}")
    print(f"  {'TOTAL':16s} n={tot['n']:3d}  both={tot['both']:3d}  "
          f"s1-only={tot['s1']:3d}  s2-only={tot['s2']:3d}  neither={tot['neither']:3d}")
    return out


def phase3g(spec, subjects, out_dir, n_jobs=-1):
    """
    Within-session 5-fold CV on the TRAIN session, against the cross-session score.

    NOTE ON --n-jobs, fixed 2026-07-30
    ----------------------------------
    This function used to hardcode n_jobs=-1 in all three sklearn calls and ignore the
    command-line flag entirely. `--phase 3g --n-jobs 6` therefore grabbed every core
    anyway. That is worse than a slow default: the flag was silently a lie, so running
    two phases side by side oversubscribed the machine while both command lines claimed
    to be leaving cores free. The flag is honoured now.

    WHY THIS MATTERS MORE ON DATASET 2 THAN IT DID ON 2a
    ----------------------------------------------------
    On 2a this test was a check that came back negative: S2 is weak within session T
    too (CV kappa .346 against cross-session .273), so its label was not an artifact of
    session transfer. It killed a hypothesis and moved on.

    On bnci2015_001 there is a subject that makes the same test load-bearing. S11 has a
    separability index of .374 -- SEVENTH of twelve, above five subjects who all decode
    better than it -- and a cross-session kappa of .05, with no decoder exceeding .07.
    The classifier-free measurement says the classes are separable in session 0A; no
    classifier can decode 0A -> 1B. Those two statements conflict, and the obvious
    reconciliation is that the structure exists in 0A and does not survive to 1B.

    That would be a THIRD failure mode, and the two-step framework has no category for
    it. If it is real, the paper says so, in the same voice it already uses for the
    Step-2 preprocessing dependence. A framework that discovers its own missing category
    on a dataset it added itself is in a much better position than one a reviewer
    corners.

    THE CAVEAT IS STRUCTURAL AND MUST TRAVEL WITH EVERY NUMBER HERE
    ---------------------------------------------------------------
    The two columns are not directly comparable. 5-fold CV trains on 4/5 of one session
    and tests on the same recording day; the cross-session score trains on all of one
    session and tests on a different day. Part of every gap is training-set size rather
    than nonstationarity. On 2a, S5 makes this concrete with a NEGATIVE gap. These are
    directional evidence, not effect sizes.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import cohen_kappa_score, make_scorer
    from sklearn.model_selection import (cross_val_score, permutation_test_score,
                                         StratifiedKFold)
    from sklearn.pipeline import Pipeline
    from mne.decoding import CSP
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM

    kappa_scorer = make_scorer(cohen_kappa_score)

    # CHECK THE DEPENDENCY BEFORE DOING 45 MINUTES OF WORK, NOT AFTER.
    # On 2026-07-30 this function computed all 54 Lee2019 subjects -- including the
    # 1000-permutation self-check on the first one -- and then raised SystemExit on a
    # missing phase3_comparison.csv, discarding every number. The check was correct and
    # its position was not: a precondition that can be tested in microseconds must be
    # tested before the loop.
    p3f = Path(out_dir) / "phase3_comparison.csv"
    p1f = Path(out_dir) / "phase1_results.csv"
    for f, phase in ((p1f, "1"), (p3f, "3")):
        if not f.exists():
            raise SystemExit(
                f"FAIL: {f} not found. Phase 3g compares within-session CV against the "
                f"cross-session scores, so phase {phase} must run first:\n"
                f"    python run_phase.py --phase {phase} --dataset {spec.key}\n"
                f"Checked before any subject is processed, so nothing has been wasted.")

    ds = _dataset(spec)
    verify_subj = subjects[0]          # self-check target; any subject will do
    rows = []

    for subj in subjects:
        d = _prepare(spec, subj, ds)
        X, y = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)      # TRAIN session only
        Cov = Covariances(estimator=P.COV_ESTIMATOR).transform(X)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

        pipe = Pipeline([("csp", CSP(n_components=P.N_CSP_SINGLE, reg=None, log=True)),
                         ("lda", LinearDiscriminantAnalysis())])
        s_csp = cross_val_score(pipe, X, y, scoring=kappa_scorer, cv=cv, n_jobs=n_jobs)
        s_mdm = cross_val_score(MDM(), Cov, y, scoring=kappa_scorer, cv=cv, n_jobs=n_jobs)

        perm_p = float("nan")
        if subj == verify_subj:
            _, _, perm_p = permutation_test_score(
                MDM(), Cov, y, scoring=kappa_scorer, cv=cv,
                n_permutations=P.N_PERM, random_state=0, n_jobs=n_jobs)

        rows.append(dict(subject=subj,
                         cv_kappa_csp=s_csp.mean(), cv_kappa_csp_sd=s_csp.std(),
                         cv_kappa_mdm=s_mdm.mean(), cv_kappa_mdm_sd=s_mdm.std(),
                         recomputed_mdm_perm_p=perm_p, n_trials_train=len(y)))
        print(f"S{subj}: within-train CV  CSP+LDA k={s_csp.mean():.4f} "
              f"(sd {s_csp.std():.3f}) | MDM k={s_mdm.mean():.4f}", flush=True)

    out = pd.DataFrame(rows).set_index("subject")

    # Land the expensive part on disk BEFORE the merge and the self-check. Everything
    # after this line is cheap arithmetic that can be redone in a second; everything
    # before it took the better part of an hour. If a later step raises, this file
    # survives and the run is resumable by hand.
    raw_path = Path(out_dir) / "phase3g_cv_raw.csv"
    out.to_csv(raw_path)
    print(f"\n[checkpoint] wrote {raw_path} ({len(out)} subjects) before merging",
          flush=True)

    p1 = pd.read_csv(p1f).set_index("subject")
    p3 = pd.read_csv(p3f).set_index("subject")
    out["cross_kappa_csp"] = p1["kappa"]
    out["cross_kappa_mdm"] = p3["kappa_mdm"]
    out["gap_csp"] = out["cv_kappa_csp"] - out["cross_kappa_csp"]
    out["gap_mdm"] = out["cv_kappa_mdm"] - out["cross_kappa_mdm"]

    # ---- SELF-CHECK: does this script's CV mirror phase 3's permutation test? --
    # Without this, a preprocessing divergence between the two scripts would produce
    # two internally consistent tables that describe different data, and nothing
    # would say so.
    ref = p3.loc[verify_subj, "mdm_perm_p"]
    got = out.loc[verify_subj, "recomputed_mdm_perm_p"]
    ok = abs(ref - got) < 1e-9
    print(f"\n[SELF-CHECK] S{verify_subj} MDM permutation p: phase3={ref:.6f}  "
          f"recomputed={got:.6f}  -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("SELF-CHECK FAILED: this run's preprocessing/CV does not "
                         "mirror phase 3. Do not use these numbers.")

    path = Path(out_dir) / "phase3g_within_session.csv"
    out.to_csv(path)
    print(f"\nwrote {path}")
    cols = ["cv_kappa_csp", "cross_kappa_csp", "gap_csp",
            "cv_kappa_mdm", "cross_kappa_mdm", "gap_mdm"]
    print(out[cols].round(4).to_string())

    # ---- the read-out this phase exists for --------------------------------
    sep = None
    p2f = Path(out_dir) / "phase2_separability.csv"
    if p2f.exists():
        sep = pd.read_csv(p2f).set_index("subject")["sep_ratio"]

    print("\n=== transfer deficit, ranked (within-train CV minus cross-session) ===")
    print(f"{'subj':>5} {'sep':>7} {'within':>8} {'cross':>8} {'gap':>8}   flag")
    for s_, r in out.sort_values("gap_csp", ascending=False).iterrows():
        sv = f"{sep.loc[s_]:.3f}" if sep is not None and s_ in sep.index else "  -  "
        # The S11 signature: decodes within session, does not transfer, and the
        # classifier-free index did not call it a failure.
        flag = ""
        if (round(r.cv_kappa_csp, GATE_ROUND) > GATE_WITHIN and
                round(r.cross_kappa_csp, GATE_ROUND) < GATE_CROSS):
            flag = "TRANSFER FAILURE: decodes within session, does not transfer"
        elif r.gap_csp < 0:
            flag = "negative gap (cross > within; training-set size, not transfer)"
        low = "  [low]" if spec.low_performers and s_ in spec.low_performers else ""
        print(f"  S{s_:<3} {sv:>7} {r.cv_kappa_csp:>8.3f} {r.cross_kappa_csp:>8.3f} "
              f"{r.gap_csp:>+8.3f}   {flag}{low}")

    print("\nHow to read this. A subject that is weak in BOTH columns is weak, full")
    print("stop, and the neural-failure label stands. A subject that is strong within")
    print("session and near chance across it did not fail to generate the signal; it")
    print("failed to keep it stable across recording days, which is a different claim")
    print("and needs a different word in the manuscript.")
    print("\nThe caveat travels with every number above: 5-fold CV trains on 4/5 of one")
    print("session and tests the same day, the cross-session score trains on a whole")
    print("session and tests another day, so part of every gap is training-set size.")
    print("Directional evidence, not effect sizes.")
    return out

# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(bci_datasets.REGISTRY))
    ap.add_argument("--phase", choices=["1", "2", "3", "3b", "3g", "3h", "3i", "3j", "3k", "3l", "3m", "3n", "3o", "3p", "3q"])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--subjects", help="e.g. 1-5 or 1,3,7. Default: all in the registry.")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--dl-controls-only", action="store_true",
                    help="phase 3p: run only the positive/negative/determinism controls")
    ap.add_argument("--dl-protocol", choices=["A", "B"], default="A",
                    help="phase 3p training protocol: A = fixed epochs (primary), B = early stopping + EEGNet BN momentum .1")
    ap.add_argument("--n-perm", type=int, default=P.N_PERM,
                    help="ONLY lower this for a timing probe. The archived nulls and "
                         "every published p-value use 1000.")
    ap.add_argument("--force", action="store_true",
                    help="phase 3b / 3h: recompute subjects that already have archived nulls")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print(bci_datasets.summary())
        return

    P.preflight()          # wrong-conda-env check, before anything imports mne

    spec = bci_datasets.get(args.dataset)
    subjects = list(spec.subjects)
    if args.subjects:
        subjects = []
        for part in args.subjects.split(","):
            if "-" in part:
                a, b = part.split("-")
                subjects += list(range(int(a), int(b) + 1))
            else:
                subjects.append(int(part))

    if args.probe:
        sys.exit(probe(spec, subjects))

    if not args.phase:
        ap.error("give --phase or --probe")

    if not spec.verified:
        print(f"\n*** {spec.key} is marked verified=False in bci_datasets.py. ***")
        print("*** Run --probe first. The registry's trial counts are unconfirmed and ***")
        print("*** the trials-per-channel ratio depends on them.                      ***\n",
              flush=True)

    Path(spec.out_dir).mkdir(parents=True, exist_ok=True)
    P.env_banner({"dataset": spec.key, "subjects": len(subjects),
                  "resample": P.RESAMPLE_HZ, "n_perm": args.n_perm, "seed": P.SEED})

    if args.phase == "1":
        phase1(spec, subjects, spec.out_dir)
    elif args.phase == "2":
        phase2(spec, subjects, spec.out_dir)
    elif args.phase == "3":
        phase3(spec, subjects, spec.out_dir)
    elif args.phase == "3b":
        phase3b(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3g":
        phase3g(spec, subjects, spec.out_dir, n_jobs=args.n_jobs)
    elif args.phase == "3h":
        phase3h(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3i":
        phase3i(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3j":
        phase3j(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3k":
        phase3k(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3l":
        phase3l(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3m":
        phase3m(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, n_perm=args.n_perm, force=args.force)
    elif args.phase == "3n":
        phase3n(spec, subjects, spec.out_dir, force=args.force)
    elif args.phase == "3o":
        phase3o(spec, subjects, spec.out_dir, force=args.force)
    elif args.phase == "3q":
        phase3q(spec, subjects, spec.out_dir, n_jobs=args.n_jobs)
    elif args.phase == "3p":
        phase3p(spec, subjects, spec.out_dir, spec.nulls_dir,
                n_jobs=args.n_jobs, force=args.force, protocol=args.dl_protocol,
                controls_only=args.dl_controls_only)


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
