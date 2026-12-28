"""
bci_datasets.py -- the registry of datasets the diagnostic pipeline can run on.

WHY THIS EXISTS
---------------
The JNE desk rejection named two causes, and one was validation on a single small public
dataset. Adding a second dataset means the phase scripts stop being 2a-specific. This module
holds everything that VARIES between datasets, so that `bci_pipeline.py` can hold everything
that must NOT vary.

THE RULE THAT MAKES THE MULTI-DATASET CLAIM DEFENSIBLE
------------------------------------------------------
No analysis hyperparameter is per-dataset. TMIN, TMAX, BANDS, N_CSP_SINGLE, N_CSP_FB,
K_BEST, the covariance estimator and the permutation count all live in bci_pipeline.py and
are identical everywhere. If a reviewer can point at a knob that was turned differently on
dataset 2, the whole cross-dataset argument collapses into "he tuned until it worked."
The only per-dataset entries below are facts about the recording, not choices about analysis.

SESSION POLICY
--------------
Every dataset is run as train-on-first-session, test-on-second-session, matching 2a's T/E
protocol. Some subjects have a third session (BNCI2015_001 subjects 8-11 have A/B/C). That
third session is DELIBERATELY UNUSED and the run logs say so per subject. Using it for some
subjects and not others would make the protocol subject-dependent, and a protocol that
varies with the subject cannot support a per-subject claim.

WHAT HAS NOT BEEN VERIFIED YET
------------------------------
The entries for bnci2015_001 and lee2019_mi were written from MOABB's documentation and
source, NOT from loaded data, because neither dataset was downloadable at the time of
writing. `run_phase.py --probe` loads one subject and checks every field below against the
actual recording. RUN IT FIRST. Anything marked `verified=False` is a claim, not a fact.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    key: str                       # our short name, used on the command line
    moabb_class: str               # attribute name in moabb.datasets
    label: str                     # human-readable, for logs and figure captions
    n_subjects: int
    subjects: Tuple[int, ...]
    n_classes: int
    # Class names in INTEGER-CODE ORDER: class_names[i] is what code i+1 means. NOT
    # alphabetical order, although for annotation-backed datasets the two coincide and
    # this field used to say "alphabetical" for that reason.
    #
    # The distinction became real on 2026-07-30. MNE's events_from_annotations with
    # event_id=None numbers descriptions in SORTED order, so for 2a and BNCI2015-001
    # code order IS alphabetical order. Lee2019 carries no annotations; its codes come
    # from a stim channel written by MOABB, whose event_id is {right_hand: 1,
    # left_hand: 2} -- the reverse of alphabetical. Keeping the old "alphabetical" rule
    # would have printed every Lee2019 class label backwards while every number stayed
    # correct, which is the hardest kind of error to notice.
    class_names: Tuple[str, ...]
    sfreq: float                   # native sampling rate, Hz
    n_channels: int                # EEG channels after dropping EOG/EMG
    trials_per_class_per_session: Optional[int]
    citation_key: str              # key in refs_source.py
    legacy_paths: bool = False     # write results/phase1_results.csv, not results/<key>/
    verified: bool = False         # has --probe confirmed the fields above against data?
    notes: str = ""
    known_issues: Tuple[str, ...] = field(default_factory=tuple)

    # ---- figure parameters -------------------------------------------------
    # WHICH SUBJECTS ARE "LOW PERFORMERS" IS NOT DERIVABLE, AND MUST NOT BE GUESSED.
    # 2a's failing set is S2/S5/S6 and no automatic rule reproduces it cleanly:
    #   sorted phase1 kappa .269 .273 .282 | .394 .579 .588 .662 .694 .704
    # The gap below S4 is .112, the gap above S4 is .185, so "largest gap" selects
    # {2,4,5,6}, not {2,5,6}. The literature's 70%-accuracy criterion converts to
    # kappa .600 at 4 classes and selects SIX subjects. The published set is the
    # cluster at kappa ~ .27, chosen and stated in the manuscript.
    # So this is an explicit per-dataset decision, recorded here, and plot_dataset.py
    # REFUSES to plot a dataset that has not made it. `--suggest-low` prints the
    # sorted kappas, every gap, and what each candidate rule would select.
    # Loader override. None = MOABB's get_data(). "private_sessions" = call
    # _get_single_subject_data directly, to work around a confirmed MOABB 1.5.0 bug that
    # silently returns ONE session (and the wrong one) for Lee2019. See
    # bci_pipeline.load_subject for the full diagnosis. Declared here rather than
    # special-cased in the loader so the workaround is visible in the registry.
    loader: Optional[str] = None
    low_performers: Optional[Tuple[int, ...]] = None
    # Hand-tuned scatter label offsets in points, {subject: (dx, dy)}. Only needed
    # where auto-placement collides; everything else is placed automatically.
    label_offsets: Optional[dict] = None

    @property
    def out_dir(self) -> str:
        return "results" if self.legacy_paths else f"results/{self.key}"

    @property
    def nulls_dir(self) -> str:
        return "permutation_nulls" if self.legacy_paths else f"permutation_nulls/{self.key}"

    @property
    def trials_per_channel(self) -> Optional[float]:
        """
        Trials per class per session divided by channel count. This is the effective sample
        size per parameter for CSP's class covariance, and it is the axis on which this
        paper's one owned fragility (the ledoit_wolf attenuation of S5's delta-kappa) lives.
        2a sits at 3.27. Below about 1 the shrinkage choice starts to dominate the result.
        """
        if self.trials_per_class_per_session is None:
            return None
        return self.trials_per_class_per_session / self.n_channels


REGISTRY = {}


def _add(spec: DatasetSpec):
    REGISTRY[spec.key] = spec
    return spec


# ---------------------------------------------------------------------------
# The reference dataset. Everything about this entry is VERIFIED, because every
# number in the submitted manuscript came out of it.
# ---------------------------------------------------------------------------
_add(DatasetSpec(
    key="bnci2014_001",
    moabb_class="BNCI2014_001",
    label="BCI Competition IV Dataset 2a",
    n_subjects=9,
    subjects=tuple(range(1, 10)),
    n_classes=4,
    # MNE's events_from_annotations(event_id=None) numbers descriptions in SORTED order,
    # so the integer codes are feet=1, left_hand=2, right_hand=3, tongue=4. Note that
    # phase1_baseline.py defines EVENT_ID = dict(left_hand=1, right_hand=2, feet=3,
    # tongue=4) and then NEVER USES IT. That dict is wrong and dead; the alphabetical
    # mapping above is what the results were actually computed with. Do not "fix" the
    # dead dict into live code without re-running everything.
    class_names=("feet", "left_hand", "right_hand", "tongue"),
    sfreq=250.0,
    n_channels=22,
    trials_per_class_per_session=72,
    citation_key="tangermann2012",
    legacy_paths=True,
    verified=True,
    notes="Sessions are T (train) and E (evaluation). 288 trials per session, balanced "
          "72/72/72/72, which is why kappa is exact. All submitted results come from here.",
    # CONSISTENCY QUESTION, unresolved as of 2026-07-30, and it must be resolved before
    # the revision ships. This is the published set: the cluster at kappa ~ .27. The 70%
    # accuracy criterion used for bnci2015_001 converts to kappa < .600 at 4 classes and
    # would select S2, S4, S5, S6, S7 and S9 here -- six, not three.
    # The good news is that this is a PRESENTATION choice, not an analysis gate:
    # phase3b runs the permutation test on every subject regardless, so changing this
    # tuple changes which subjects are marked in the figures and nothing else. Applying
    # one stated criterion to both datasets therefore costs nothing and removes the
    # cherry-picking objection outright.
    #
    # RESOLVED 2026-07-30 (hard rule 10). The criterion is "not better than chance",
    # kappa <= 0, applied identically to all three datasets, used ONLY to annotate
    # figures and state a prevalence, NEVER to exclude a subject from any analysis.
    # It selects NOBODY here: 2a's minimum is S6 at kappa .269. That empty set is the
    # rule's output, not a missing value.
    #
    # Why this rule and not the previous (2, 5, 6). Four candidates were computed on all
    # three datasets by low_performer_rules.py; see materials_to_write/10_*.md.
    #   - It is the only candidate whose definition does not reference the observed
    #     spread, so there is nothing in it to tune after seeing the data.
    #   - It is the only candidate that does not move r on any dataset. Removing the
    #     subjects selected by the largest-gap rule takes 2a's r from .888 to .215, and
    #     the 70% rule takes Lee2019 from p < .0001 to p = .23 -- because excluding low
    #     performers truncates the range of the variable being correlated. Any rule used
    #     as an exclusion filter is indistinguishable from choosing a flattering subset.
    #   - The 70% criterion was defined for WITHIN-session performance. On Lee2019 the
    #     published within-session CSP mean is 68.57% (Kwon et al. 2020), so it already
    #     labels about half that cohort before any transfer is attempted.
    # COST, accepted knowingly: the (2, 5, 6) annotation disappears from a figure that
    # has already been through one submission.
    low_performers=(),
    # Verbatim from the submitted plot_figure2_separability.py, so the archived
    # figure is reproduced exactly. docs/NEXT_SESSION.md has a pending nudge here
    # (S5 down, S4 needs its own up offset); it is a one-line edit in this dict now
    # rather than a code change, and it changes a SUBMITTED figure, so decide
    # deliberately rather than in passing.
    label_offsets={2: (10, -1), 5: (-3, 10), 6: (9, -10), 9: (-24, 2)},
))

# ---------------------------------------------------------------------------
# Second dataset: the low-risk one. Small download (1.83 GB from TU Graz), and the
# best trials-per-channel ratio of any multi-session candidate (7.7 against 2a's
# 3.27), which is the regime where the ledoit_wolf sensitivity is LEAST likely to
# dominate. It buys robustness, not sample size.
# ---------------------------------------------------------------------------
_add(DatasetSpec(
    key="bnci2015_001",
    moabb_class="BNCI2015_001",
    label="BNCI2015-001 (Faller et al. 2012)",
    n_subjects=12,
    subjects=tuple(range(1, 13)),
    n_classes=2,
    class_names=("feet", "right_hand"),     # alphabetical, per the same MNE rule
    sfreq=512.0,
    n_channels=13,
    trials_per_class_per_session=100,
    citation_key="faller2012",
    verified=True,        # --probe 2026-07-30, subjects 1 and 8: every field matched
    notes="Train on session 0A, test on session 1B. Subjects 8-11 also have a session 2C, "
          "which is NOT used, so the protocol is identical for all 12 subjects. "
          "Probe confirmed: 512 Hz, 13 EEG ch, annotations ['feet','right_hand'] -> codes "
          "[1,2], 100 trials per class per session, X (200, 13, 500) after resampling. "
          "NOTE the 500 samples against 2a's 501: 0.5-2.5 s at 512 Hz is 1025 samples and "
          "1025 * 250/512 = 500.5, which MNE floors to 500. One sample in five hundred; "
          "it changes no covariance materially, but state it in Methods rather than let a "
          "reader find it in the shapes.",
    # 70% accuracy criterion, which at 2 classes is kappa < .400. Chosen because it is
    # the literature's standard usability threshold (Blankertz et al. 2010 phrase the
    # same 20% figure as failing to reach a level criterion; Sannelli et al. 2019 use it
    # at scale), NOT because it flattered this dataset. It happens to coincide here with
    # both the bottom-4 rule and a .19 gap between S10 (.26) and S6 (.45), so all three
    # candidate rules agree. They do NOT agree on 2a, where this same criterion selects
    # six subjects rather than the three the manuscript discusses -- see the note on the
    # 2a entry. Whichever way that is resolved, it must be resolved the same way for both.
    #
    # RESOLVED 2026-07-30: kappa <= 0, the same rule as every other entry. It selects
    # NOBODY here -- the minimum is S12 at kappa .020, which is a weak subject rather
    # than a subject at chance. The previous (8, 10, 11, 12) came from the 70% accuracy
    # criterion, which the 2a entry explains is not applied anywhere else.
    low_performers=(),
    known_issues=(
        "trials_per_class_per_session is DISPUTED: the MOABB dataset page's metadata block "
        "says 200 per session, the MOABB benchmark paper's measured Table 1 says 100. "
        "--probe resolves it. Either way the ratio (7.7 or 15.4) is the best on the list.",
        "MOABB states the session count three different ways (snapshot 2, metadata 3, prose "
        "'some subjects have three'). Resolved from moabb/datasets/bnci/bnci_2015.py: "
        "subjects 8, 9, 10, 11 have A/B/C; the other eight have A/B only.",
        "Two classes, not four. The separability index is defined over all class pairs, so "
        "with two classes the between-class term is a single distance rather than a mean "
        "over six pairs. The formula is unchanged; its variance is not. Say this in Methods.",
    ),
))

# ---------------------------------------------------------------------------
# Third dataset: the one that buys sample size. 54 subjects takes the r = .89
# confidence interval from [.55, .98] to about [.81, .93]. Blocked on bandwidth
# as of 2026-07-30 (measured 43.6 KB/s from Beijing to Wasabi Tokyo = 16.8 days).
# ---------------------------------------------------------------------------
_add(DatasetSpec(
    key="lee2019_mi",
    moabb_class="Lee2019_MI",
    label="OpenBMI MI (Lee et al. 2019)",
    n_subjects=54,
    subjects=tuple(range(1, 55)),
    n_classes=2,
    # CODE ORDER, NOT ALPHABETICAL. MOABB's Lee2019 event_id is {right_hand: 1,
    # left_hand: 2}; the probe read it off the dataset object and disagreed with the
    # alphabetical guess that was here before. Kappa and the separability index are
    # unaffected -- both are symmetric in the class labels -- but every figure legend
    # and every sentence naming a class would have been reversed.
    class_names=("right_hand", "left_hand"),
    # kappa <= 0 -- the same rule as the other two entries, which select nobody. These
    # seventeen are the subjects the cross-session pipeline cannot separate at all:
    # 17/54 = 31.5% of the cohort. Measured, from results/lee2019_mi/phase1_results.csv
    # on 2026-07-30; re-derive with `python low_performer_rules.py results` rather than
    # trusting this tuple.
    low_performers=(4, 8, 11, 14, 15, 16, 17, 20, 22, 27, 30, 31, 35, 40, 46, 50, 54),
    sfreq=1000.0,
    n_channels=62,
    trials_per_class_per_session=50,
    citation_key="lee2019",
    # Probe clean on subjects 1 and 2, 2026-07-30: two sessions of differing length,
    # 1000 Hz, 62 EEG ch, markers from the stim channel, codes [1, 2], counts [50, 50].
    verified=True,
    loader="private_sessions",     # MOABB 1.5.0 bug; see bci_pipeline.load_subject
    notes="Two sessions, offline (train) then online (test), structurally the same shape "
          "as 2a's T/E. Baseline comparator for a sanity check is Kwon et al. 2020 TNNLS "
          "Table II (CSP 68.57, FBCSP 70.59, within-session), see refs_source kwon2020.",
    known_issues=(
        "RESOLVED 2026-07-30 by reading the .mat directly: EEG_MI_train holds 100 "
        "trials, i.e. 50 per class per session, so the registry's 50 and the ratio of "
        "0.81 are correct. EEG_MI_test holds another 100; test_run=True would make it "
        "100 per class and lift the ratio to 1.61, but whether those labels are usable "
        "is a SEPARATE question and the MOABB docstring says they are not. Left at the "
        "default (train_run only) because that is what the benchmark literature uses.",
        "MOABB 1.5.0 BUG: get_data returns ONE session for this dataset, and it is "
        "session 2 wearing the label '1'. loader='private_sessions' works around it. "
        "Full diagnosis in bci_pipeline.load_subject. Re-check on any moabb upgrade.",
        "62 channels against 50 trials per class = ratio 0.81, WORSE than 2a's 3.27. This "
        "is the dataset where the ledoit_wolf sensitivity is most likely to bite. That is "
        "exactly why bnci2015_001 is run alongside it rather than instead of it.",
        "64.85 GB across 108 files. pooch has no resume; use fetch_datasets.py.",
    ),
))


def get(key: str) -> DatasetSpec:
    if key not in REGISTRY:
        raise KeyError(f"unknown dataset {key!r}. known: {sorted(REGISTRY)}")
    return REGISTRY[key]


def summary() -> str:
    w = max(len(k) for k in REGISTRY)
    out = [f"{'key'.ljust(w)}  {'subj':>4} {'cls':>4} {'ch':>4} {'sfreq':>7} "
           f"{'tr/cls':>7} {'ratio':>6}  verified  label"]
    out.append("-" * (w + 74))
    for k, s in REGISTRY.items():
        ratio = f"{s.trials_per_channel:.2f}" if s.trials_per_channel else "?"
        tpc = s.trials_per_class_per_session or "?"
        out.append(f"{k.ljust(w)}  {s.n_subjects:>4} {s.n_classes:>4} {s.n_channels:>4} "
                   f"{s.sfreq:>7.0f} {str(tpc):>7} {ratio:>6}  "
                   f"{'yes' if s.verified else 'NO ':>8}  {s.label}")
    return "\n".join(out)


if __name__ == "__main__":
    print(summary())
    for k, s in REGISTRY.items():
        if s.known_issues:
            print(f"\n{k}:")
            for i, issue in enumerate(s.known_issues, 1):
                print(f"  {i}. {issue}")
