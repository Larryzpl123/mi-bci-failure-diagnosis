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
        if r.cv_kappa_csp > 0.20 and r.cross_kappa_csp < 0.10:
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
    ap.add_argument("--phase", choices=["1", "2", "3", "3b", "3g", "3h"])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--subjects", help="e.g. 1-5 or 1,3,7. Default: all in the registry.")
    ap.add_argument("--n-jobs", type=int, default=-1)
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


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
