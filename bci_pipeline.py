"""
bci_pipeline.py -- everything that must be IDENTICAL across datasets.

This module is the extraction of the shared code that phase1_baseline.py,
phase2_separability.py, phase3_stronger_methods.py and phase3b_permutation.py each had
their own near-copy of. Four near-copies of a loader is four chances for them to drift,
and a drift between phase 2's epochs and phase 3b's epochs would produce a separability
index and a delta-kappa computed on different data while every script still printed
"done".

THE CONTRACT
------------
Every constant below is a GLOBAL analysis choice, not a per-dataset one. Nothing in
bci_datasets.py may override any of them. If dataset 2 needed a different TMAX to work,
that would be a finding about the method, not a configuration detail, and it would belong
in the Discussion rather than in a config file.

TWO DELIBERATE CHANGES FROM THE ORIGINAL SCRIPTS, BOTH VERIFIED NO-OPS ON 2a
----------------------------------------------------------------------------
1. `separability_ratio` derives the class set from the labels instead of hardcoding
   CLASSES = [1, 2, 3, 4]. On 2a the derived set IS [1, 2, 3, 4], so the output is
   bit-identical (test_refactor_equivalence.py asserts this on synthetic SPD data).
   On any 2-class dataset the hardcoded version would have silently computed the index
   over classes that do not exist, produced empty slices, and returned nan or crashed.
2. Optional resampling to a common rate. For 2a, native sfreq == RESAMPLE_HZ, so the
   resample step is SKIPPED ENTIRELY rather than being a 250->250 round trip, because a
   round trip through MNE's resampler is not guaranteed to be the identity.

Both changes are gated by verify_refactor.py, which re-runs 2a end to end through this
module and compares against the archived CSVs to full float precision.
"""
import numpy as np

# ---------------------------------------------------------------------------
# GLOBAL ANALYSIS CONSTANTS -- identical for every dataset, no exceptions.
# Values copied verbatim from the submitted scripts.
# ---------------------------------------------------------------------------
FMIN, FMAX = 8.0, 30.0          # mu + beta, the single-band motor-imagery window
TMIN, TMAX = 0.5, 2.5           # seconds after cue; a 2 s window inside the imagery period
N_CSP_SINGLE = 6                # single-band CSP components (3 pairs)
N_CSP_FB = 4                    # CSP components per sub-band in FBCSP (2 pairs)
K_BEST = 8                      # features kept by mutual-information selection
N_PERM = 1000                   # permutations
SEED = 0
COV_ESTIMATOR = "oas"           # shrinkage; the primary estimator
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]

# Resample every dataset to 2a's native rate so that a trial contributes the same number
# of samples to a covariance estimate everywhere. Without this, BNCI2015_001 at 512 Hz
# would get a better-conditioned per-trial covariance than 2a purely because of its
# sampling rate, which would confound any cross-dataset statement about estimator
# stability. Set to None to disable.
RESAMPLE_HZ = 250.0

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_session(raws_dict):
    """
    Concatenate the runs of one session into a single unfiltered Raw, EEG channels only.
    Runs are ordered by sorted key, exactly as in the original scripts.

    EXCEPT: a stim channel is kept when the Raw carries no annotations, because then the
    stim channel is the ONLY record of when the trials happened. This is the Lee2019
    case. Dropping it here was the real cause of the 2026-07-30 failure -- the traceback
    pointed at mne.Epochs, four frames and one file away from the pick() that had already
    thrown the trial markers away. Datasets that do have annotations (2a, BNCI2015-001)
    take the original branch unchanged, so their channel sets are bit-identical.
    """
    import mne
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    if len(raw.annotations):
        raw.pick(picks="eeg")                   # drops EOG/EMG -- the original path
    else:
        keep = mne.pick_types(raw.info, eeg=True, stim=True)
        if not len(mne.pick_types(raw.info, eeg=False, meg=False, stim=True)):
            raise RuntimeError(
                "Raw has no annotations and no stim channel: there is no record of when "
                "the trials occurred. Refusing to return data that would epoch to zero "
                "trials and fail somewhere unrelated.")
        raw.pick(keep)
    return raw


def load_subject(spec, subj, ds):
    """
    Return MOABB's {session: {run: Raw}} for one subject, working around a confirmed
    MOABB 1.5.0 bug for datasets that declare loader="private_sessions".

    THE BUG, diagnosed 2026-07-30 against moabb 1.5.0
    -------------------------------------------------
    Lee2019._get_single_subject_data names sessions ZERO-indexed:

        session_name = str(session - 1)      # sessions=(1, 2) -> keys '0' and '1'

    while the filter above it in get_data matches ONE-indexed names. The intersection
    of {'0','1'} with {'1','2'} is {'1'}, so the default call returns exactly one
    session, and the session it returns is SESSION 2 wearing the label '1'. Requesting
    either session alone returns an empty dict, because the single generated key never
    matches the single expected name.

    Verified by reading the raw .mat files directly:
        session1 EEG_MI_train  1,418,040 samples
        session2 EEG_MI_train  1,519,160 samples
        Lee2019_MI().get_data(subjects=[1])  ->  1,519,160 samples

    A cross-session protocol built on that would train on session 2, have no test
    session, and report nothing wrong. This project's own hard rule 3 is that "the code
    ran" is not "it found the right answer"; this is that failure in a dependency.

    THE WORKAROUND
    --------------
    Call _get_single_subject_data directly. It is MOABB's own loader, producing MOABB's
    own Raw objects with MOABB's own annotations, so the analysis path is unchanged; the
    only thing skipped is the broken filter. Keys come back '0' and '1', which sort into
    the correct chronological order, so session_keys() needs no special case.

    This is version-specific. requirements.txt pins moabb==1.5.0, and the assertion below
    fires if a future version changes the behaviour rather than letting it pass silently.
    """
    if getattr(spec, "loader", None) != "private_sessions":
        return ds.get_data(subjects=[subj])[subj]

    data = ds._get_single_subject_data(subj)
    if len(data) < 2:
        raise RuntimeError(
            f"{spec.key}: the private-loader workaround returned {len(data)} session(s) "
            f"({sorted(data)}). It was written against moabb 1.5.0, where it returns 2. "
            f"Check the installed moabb version before touching anything downstream.")

    # A dependency bug that hands back the same session twice would be invisible in every
    # downstream number, so verify the sessions actually differ before using them.
    lens = {}
    for sk, runs in data.items():
        rk = sorted(runs)[0]
        lens[sk] = runs[rk].n_times
    if len(set(lens.values())) < len(lens):
        raise RuntimeError(
            f"{spec.key} subject {subj}: sessions have identical lengths {lens}. "
            f"Either the workaround is returning the same session twice, or this "
            f"subject genuinely has two equal-length sessions. Verify before proceeding.")
    return data


def session_keys(subject_data, spec):
    """
    Return (train_key, test_key, unused_keys). Train is the first session by sorted key,
    test is the second. Any further session is returned as unused and the caller logs it.
    A subject with fewer than two sessions is a hard error, not a skip: silently dropping
    a subject changes n without changing anything that reports n.
    """
    keys = sorted(subject_data.keys())
    if len(keys) < 2:
        raise RuntimeError(
            f"{spec.key}: subject has {len(keys)} session(s) ({keys}); the train-on-one/"
            f"test-on-another protocol needs at least 2. Do not skip this subject silently.")
    return keys[0], keys[1], keys[2:]


def raw_events(raw):
    """
    Return (events, source) for a MOABB Raw, where source is "annotations" or "stim".

    WHY THIS IS NOT JUST events_from_annotations
    --------------------------------------------
    MOABB is not uniform about where it puts trial markers, and nothing in its API says
    which convention a given dataset uses:

        GDF-backed  (BCI IV 2a, BNCI2015-001)   MNE annotations, no stim channel
        .mat-backed (Lee2019_MI)                a "STI 014" stim channel, NO annotations

    Calling events_from_annotations on the second kind returns an EMPTY event array. MNE
    then does not complain about the events; it fails several frames deeper inside
    Epochs.__init__ with

        ValueError: max() arg is an empty sequence

    which names neither the dataset, nor the events, nor the cause. That message cost a
    diagnosis on 2026-07-30 and is the reason this function exists and says so out loud.

    Annotations are preferred when both are present, so the codes for 2a and
    BNCI2015-001 are bit-identical to the submitted analysis: events_from_annotations
    with event_id=None numbers the descriptions in SORTED order.

    The two sources do NOT share a naming convention. Sorted-description order is
    alphabetical; a stim channel's integer values are whatever MOABB wrote, and for
    Lee2019 that is {right_hand: 1, left_hand: 2} -- reversed. Nothing numeric depends
    on which is which (kappa and the separability index are both symmetric in the class
    labels), but the names do, so bci_datasets.DatasetSpec.class_names is defined in
    integer-code order and --probe prints the dataset's own event_id to check it.
    """
    import mne
    if len(raw.annotations):
        events, _ = mne.events_from_annotations(raw, verbose=False)
        src = "annotations"
    elif len(mne.pick_types(raw.info, eeg=False, meg=False, stim=True)):
        # shortest_event=0 matches MOABB's own paradigm code verbatim, so this path sees
        # exactly the events MOABB's own benchmarks see. On a synthetic single-sample
        # pulse train MNE's default shortest_event=2 happened to find the same events
        # (checked, mne 1.12.1) -- the point is not that the default is broken, it is
        # that agreeing with MOABB is not something to leave to a default that could
        # change.
        events = mne.find_events(raw, shortest_event=0, verbose=False)
        src = "stim"
    else:
        raise RuntimeError(
            "Raw has neither annotations nor a stim channel, so there are no trial "
            "markers to epoch on. Do not fall through to an empty event array: every "
            "downstream number would be computed on zero trials.")
    if len(events) == 0:
        raise RuntimeError(
            f"{src} present but produced 0 events. Epoching this would fail deep inside "
            f"MNE with an unrelated-looking message; failing here instead.")
    return events, src


def epoch_band(raw, fmin, fmax, resample_hz=RESAMPLE_HZ):
    """
    Bandpass a COPY of raw to [fmin, fmax], epoch on its trial markers, optionally
    resample.

    Order matters and is deliberate: filter at the native rate, epoch, THEN resample the
    epochs. Resampling the Raw before extracting events would put sub-sample jitter into
    the event timing (MNE documents this); resampling the epochs cannot, because the
    epochs are already cut. For 2a the resample is skipped outright.

    Returns (X, y) with X shape (n_trials, n_channels, n_times).
    """
    import mne
    # picks=None filters DATA channels only; MNE never filters a stim channel, so this
    # call is unchanged for 2a and BNCI2015-001 and safe for a Raw carrying stim.
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _src = raw_events(r)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, picks="eeg", verbose=False)
    if resample_hz is not None and abs(ep.info["sfreq"] - resample_hz) > 1e-9:
        ep = ep.resample(resample_hz, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def check_labels(ytr, yte, spec):
    """
    Fail loudly on the ways a label set can be quietly wrong. Every check here is a
    condition that would otherwise produce a plausible number from the wrong data.
    """
    ctr, cte = np.unique(ytr), np.unique(yte)
    if len(ctr) != spec.n_classes:
        raise RuntimeError(
            f"{spec.key}: training session has {len(ctr)} classes {ctr.tolist()}, "
            f"the registry says {spec.n_classes}. Either the registry is wrong or the "
            f"epoching dropped a class.")
    if not np.array_equal(ctr, cte):
        raise RuntimeError(
            f"{spec.key}: train classes {ctr.tolist()} != test classes {cte.tolist()}. "
            f"Cohen's kappa across mismatched label sets is not comparable.")
    counts = np.bincount(ytr)[ctr]
    balanced = len(set(counts.tolist())) == 1
    return dict(classes=ctr.tolist(), counts=counts.tolist(), balanced=balanced,
                n_train=len(ytr), n_test=len(yte))


# ---------------------------------------------------------------------------
# Step 1: the classifier-free separability index
# ---------------------------------------------------------------------------
def separability_ratio(covs, labels, classes=None):
    """
    Between-class geodesic spread over within-class geodesic spread, on the SPD manifold
    with the affine-invariant Riemannian metric.

    Identical to the submitted phase2_separability.py except that `classes` is derived
    from the labels when not given, instead of being hardcoded to [1, 2, 3, 4].

    With C classes the between term is the mean over C(C-1)/2 pairwise distances between
    class Frechet means: six pairs for a 4-class dataset, ONE for a 2-class dataset. The
    formula is unchanged, the variance of the estimate is not, and that difference belongs
    in Methods rather than in a footnote.

    Returns (ratio, between_spread, within_spread).
    """
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.distance import distance_riemann

    if classes is None:
        classes = np.unique(labels)
    classes = list(classes)
    if len(classes) < 2:
        raise RuntimeError(f"separability needs >= 2 classes, got {classes}")

    class_means, within = {}, []
    for c in classes:
        Cc = covs[labels == c]
        if len(Cc) == 0:
            raise RuntimeError(f"class {c} has no trials; the class set is wrong")
        mc = mean_riemann(Cc)
        class_means[c] = mc
        within.append(np.mean([distance_riemann(Cc[i], mc) for i in range(len(Cc))]))
    within_spread = np.mean(within)

    between = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            between.append(distance_riemann(class_means[classes[i]],
                                            class_means[classes[j]]))
    between_spread = np.mean(between)

    # Epsilon guard: if within_spread -> 0 the ratio blows up to inf silently. Fail
    # LOUDLY rather than clamping, because a clamp returns a misleading finite number.
    # This is a no-op on 2a: within_spread ranges 2.12-2.98 across all 9 subjects.
    if within_spread < _EPS:
        raise RuntimeError(
            f"within_spread={within_spread:.3e} < {_EPS}: within-class geodesic spread "
            "collapsed to ~0, so the separability ratio is undefined (class covariances "
            "are degenerate). If this fires, inspect the covariances; do not return a "
            "finite ratio.")
    return between_spread / within_spread, between_spread, within_spread


def separability_ratio_centroid(covs, labels, classes=None):
    """
    classDis in the MULTICLASS form of Lotte and Jeunet (2018), their Eq. (7):

        sum_i dR(Cbar_i, Cbarbar) / sum_i sigma_i

    Cbarbar is the Frechet mean OF THE CLASS MEANS -- the average of the mean covariance
    matrices from all classes, not the mean over all trials, so it does not inherit the
    class imbalance. sigma_i is the mean geodesic distance of class i's trials to their own
    class mean, exactly the dispersion separability_ratio() uses.

    WHY BOTH ESTIMATORS EXIST
    -------------------------
    separability_ratio() averages the C(C-1)/2 PAIRWISE distances between class means.
    That is what this project computed and submitted, and for TWO classes it is identical
    to Lotte and Jeunet's two-class Eq. (6). For more than two classes it is a variant of
    their published multiclass form, not that form. Rather than silently switch (which
    would change a submitted figure) or silently keep a deviation, both are computed and
    the manuscript reports the difference.

    For two classes the two are proportional -- Eq. (7) = Eq. (6) / 2 -- so every
    correlation is identical by construction. run_phase.phase2 asserts that.
    """
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.distance import distance_riemann

    if classes is None:
        classes = np.unique(labels)
    classes = list(classes)
    if len(classes) < 2:
        raise RuntimeError(f"classDis needs >= 2 classes, got {classes}")

    means, sigmas = [], []
    for c in classes:
        Cc = covs[labels == c]
        if len(Cc) == 0:
            raise RuntimeError(f"class {c} has no trials; the class set is wrong")
        mc = mean_riemann(Cc)
        means.append(mc)
        sigmas.append(np.mean([distance_riemann(Cc[i], mc) for i in range(len(Cc))]))

    grand = mean_riemann(np.stack(means))
    between = float(np.sum([distance_riemann(m, grand) for m in means]))
    within = float(np.sum(sigmas))
    if within < _EPS:
        raise RuntimeError(
            f"summed within-class dispersion {within:.3e} < {_EPS}: the dispersion "
            f"collapsed, so classDis is undefined. Inspect the covariances; do not "
            f"return a finite ratio.")
    return between / within, between, within


# ---------------------------------------------------------------------------
# Step 2: the decoders
# ---------------------------------------------------------------------------
def fit_predict_csp(Xtr, ytr, Xte, n_components=N_CSP_SINGLE, reg=None):
    """Single-band CSP+LDA. Verbatim from phase3b_permutation.py."""
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    csp = CSP(n_components=n_components, reg=reg, log=True)
    csp.fit(Xtr, ytr)
    lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr), ytr)
    return lda.predict(csp.transform(Xte))


def fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands, n_components=N_CSP_FB,
                      k_best=K_BEST, reg=None):
    """
    Filter-bank CSP + mutual-information selection + LDA. Verbatim from
    phase3b_permutation.py.

    CSP and SelectKBest are both SUPERVISED, so both are refit here on whatever ytr is
    passed. Fitting either outside this function would leak the true labels into a
    permutation null.
    """
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.feature_selection import SelectKBest, mutual_info_classif

    feats_tr, feats_te = [], []
    for bi in range(len(Xtr_bands)):
        csp = CSP(n_components=n_components, reg=reg, log=True)
        csp.fit(Xtr_bands[bi], ytr)
        feats_tr.append(csp.transform(Xtr_bands[bi]))
        feats_te.append(csp.transform(Xte_bands[bi]))
    Ftr = np.concatenate(feats_tr, axis=1)
    Fte = np.concatenate(feats_te, axis=1)
    sel = SelectKBest(mutual_info_classif, k=min(k_best, Ftr.shape[1]))
    Ftr_s = sel.fit_transform(Ftr, ytr)
    Fte_s = sel.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    return lda.predict(Fte_s)


def one_permutation(perm_idx, Xtr_bands, ytr, Xte_bands, yte, Xtr_single, Xte_single):
    """
    One paired permutation: permute the TRAINING labels once, run BOTH pipelines on that
    same permutation. Verbatim from phase3b_permutation.py, including the RNG seeding, so
    a rerun with the same seed reproduces the archived nulls exactly.
    """
    import mne
    from sklearn.metrics import cohen_kappa_score
    mne.set_log_level("ERROR")   # workers are fresh processes; the parent setting is not inherited
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)              # test labels stay intact
    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr_perm, Xte_bands)
    pred_csp = fit_predict_csp(Xtr_single, ytr_perm, Xte_single)
    k_fb = cohen_kappa_score(yte, pred_fb)
    k_csp = cohen_kappa_score(yte, pred_csp)
    return k_fb, k_csp, k_fb - k_csp


def one_permutation_mdm(perm_idx, Ctr, ytr, Cte, yte):
    """
    One CROSS-SESSION MDM permutation: permute the TRAINING labels, refit MDM on the
    training session's covariances, predict the intact TEST session.

    WHY THIS EXISTS -- read before assuming phase 3 already did it.
    ---------------------------------------------------------------
    run_phase.phase3 prints, on one line:

        S5: FBCSP k=0.100 | MDM k=0.460 | MDM perm p=0.001

    Those are NOT the same quantity tested two ways. `MDM k` is cross-session: fit on the
    training session, predict the test session. `MDM perm p` came from

        permutation_test_score(MDM(), Ctr, ytr_b, cv=StratifiedKFold(5), ...)

    which is a WITHIN-session 5-fold cross-validated test on the training session alone.
    Printed side by side, they read as a statistic and its p-value. They are a
    cross-session statistic and a within-session p-value.

    Found 2026-07-30, while checking a subject whose cross-session MDM kappa was -0.140
    with p = 0.024. Nothing was wrong with either number; the pairing was wrong, and a
    Methods paragraph had already been drafted from the printed line rather than from the
    code.

    The distinction is not cosmetic here. The transfer gate selects subjects on
    within-session CV performance, so a within-session p-value is close to what the gate
    already conditioned on: using it as the "recovery" criterion would call gate-flagged
    subjects recovered almost by construction. Recovery is a claim about crossing the
    session boundary, so the test has to cross it too.

    SEEDING. Identical to one_permutation: default_rng(SEED + perm_idx), permuting the
    training labels only. That is deliberate -- permutation i here uses the same label
    shuffle as permutation i in phase 3b, so the MDM and FBCSP nulls are paired, and the
    result does not depend on how the subject list was split across runs.

    Covariances are computed once by the caller and passed in: permuting labels does not
    change a covariance matrix, only which class it is assigned to.
    """
    from pyriemann.classification import MDM
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)              # test labels stay intact
    pred = MDM().fit(Ctr, ytr_perm).predict(Cte)
    return cohen_kappa_score(yte, pred)


def perm_pvalue(null, observed, n_perm=N_PERM):
    """
    p = (#null >= observed + 1) / (n + 1). The +1 is what makes it a valid p-value.
    With n = 1000 the floor is 1/1001 = .000999, which means "below this test's
    resolution" and must be reported as p < .001, never as p = .00099.
    """
    return (np.sum(np.asarray(null) >= observed) + 1) / (n_perm + 1)


def bonferroni_alpha(n_subjects, alpha=0.05):
    """The family-wise threshold across subjects. 2a: .05/9 = .00556."""
    return alpha / n_subjects


def env_banner(extra=None):
    """Print versions AS LOADED, not as assumed. Copied from phase3b_permutation.py."""
    import platform
    import sys
    import mne
    import sklearn
    import pandas as pd
    import joblib
    lines = [
        "=== environment (as loaded, not as assumed) ===",
        f"python     {sys.version.split()[0]}",
        f"platform   {platform.platform()}",
        f"machine    {platform.machine()}",
        f"numpy      {np.__version__}",
        f"mne        {mne.__version__}",
        f"sklearn    {sklearn.__version__}",
        f"pandas     {pd.__version__}",
        f"joblib     {joblib.__version__}",
    ]
    try:
        import pyriemann
        lines.append(f"pyriemann  {pyriemann.__version__}")
    except Exception:                                            # noqa: BLE001
        lines.append("pyriemann  NOT IMPORTED")
    for k, v in (extra or {}).items():
        lines.append(f"{k:<10} {v}")
    lines.append("=" * 46)
    print("\n".join(lines), flush=True)

def preflight():
    """
    Fail with a USEFUL message when the analysis env is not active.

    The bare ModuleNotFoundError for mne/sklearn/pyriemann has cost four separate
    debugging detours in one afternoon, every time for the same reason: the shell was
    in conda's `base` rather than `bci`. A traceback that names `import mne` does not
    say "you are in the wrong environment", so this does.
    """
    import importlib
    import sys
    need = {"mne": "mne", "sklearn": "scikit-learn", "pyriemann": "pyriemann",
            "moabb": "moabb", "pandas": "pandas", "numpy": "numpy", "scipy": "scipy"}
    missing = []
    for mod, pkg in need.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        env = __import__("os").environ.get("CONDA_DEFAULT_ENV", "(none)")
        sys.exit(
            f"\nFAIL: missing {missing}.\n"
            f"Active conda env: {env}   python: {sys.executable}\n\n"
            f"This is almost always the wrong environment, not a broken install.\n"
            f"    conda activate bci\n"
            f"and re-run. If the env really is `bci` and packages are missing,\n"
            f"    pip install -r requirements.txt\n"
            f"reinstalls the exact pinned versions that produced the archived numbers.\n")
