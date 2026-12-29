# Diagnosing motor-imagery BCI failure

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21537476.svg)](https://doi.org/10.5281/zenodo.21537476)

Code and derived results for a study that asks what kind of failure it is when a
user cannot control a motor-imagery brain-computer interface. Four answers are
possible and the study separates them:

- **methodological** failure: the information is in the signal and a stronger
  decoder recovers it;
- **transfer** failure: the information is in the signal, a decoder learns it
  within a session, and it does not survive to another recording day;
- **test session not decodable**: the subject fails across sessions, and the test
  session cannot be decoded on its own by the baseline either;
- **neural** failure: the recorded signal itself lacks sufficient discriminative
  information.

The last category is defined but never assigned: failure to recover with a finite
set of decoders does not establish it. A failure label describes a recording and a
pipeline. It is never a claim about the person.

## Datasets

The raw EEG is not redistributed here. `fetch_datasets.py` and `Download.py`
fetch it through MOABB.

| key | cohort | subjects | classes | channels | rate | trials per class per session |
|---|---|---|---|---|---|---|
| `bnci2014_001` | BCI Competition IV 2a | 9 | 4 | 22 | 250 Hz | 72 |
| `bnci2015_001` | BNCI2015-001 | 12 | 2 | 13 | 512 Hz | 100 |
| `lee2019_mi` | Lee2019 (OpenBMI) | 54 | 2 | 62 | 1000 Hz | 50 |

In every cohort the analysis trains on one session and tests on a second,
separately recorded one. Training is always on the earlier session, and **no analysis hyperparameter differs
between cohorts**: the time window, the filter bands, the CSP and FBCSP settings,
the covariance estimator and the permutation count all live in `bci_pipeline.py`
and are read from there by every dataset. `bci_datasets.py` holds only recording
facts and presentation choices.

## The four-step framework

1. **Classifier-free screen.** classDis, computed from the Riemannian geometry of
   per-trial covariance matrices: the ratio of between-class geodesic distance to
   within-class scatter, on the training session only. No classifier is trained.
   Pooled across the three cohorts (75 subjects) it correlates with cross-session
   decoding at *r* = 0.66, 95% CI [0.50, 0.77]; per cohort, 0.89 (n = 9), 0.79 (n = 12)
   and 0.58 (n = 54).
2. **Transfer gate.** Within-session 5-fold CV on the training session, compared
   against the cross-session score. A subject is flagged if
   `cv_kappa > 0.20 and cross_kappa < 0.10`. Flagging is not yet a diagnosis.
3. **Recoverability test.** For flagged subjects only, filter-bank CSP and
   Riemannian MDM are each tested against their own null distribution from
   permuted training labels. A subject is recovered (methodological failure) if a
   decoder's cross-session kappa is above zero and its p-value is below 0.05
   divided by the number of flagged subjects in that cohort.
4. **Test-session check.** For flagged subjects that were not recovered, the
   baseline is cross-validated within the test session alone. Kappa above 0.20
   means the session is decodable and the failure is one of transfer; otherwise
   the test session itself is not decodable.

Flagged: 0 of 9 (2a), 1 of 12 (BNCI2015-001), 10 of 54 (Lee2019). Of these 11, four
were recovered, six are transfer failures, and one has an undecodable test session.

The screen alone cannot tell the categories apart. Where subjects fail, they tend
to cluster on the index, and the index cannot say why. That is why steps 2 to 4
exist, and the clustering is the argument rather than a defect to be tuned away.

## An honest caveat, up front

The steps are **not equally robust**. classDis barely moves under changes
of reference, covariance estimator or artifact handling; it is close to
affine-invariant, and the robustness scripts below measure how close. The
recoverability test runs through CSP, which is not affine-invariant, so it
partly measures how the signal was prepared. One 2a subject changes category
when eye artifacts are removed, and one 2a subject that is significant under the
default CSP regularization is not significant under Ledoit-Wolf. Any claim about
"rescuing" a user has to state exactly how the signal was prepared. The
robustness scripts exist to make that dependence visible rather than to hide it.

classDis has a second, sharper limitation, and one subject in `bnci2015_001`
shows it: it measures distance between class means, while CSP optimises a
variance ratio along spatial filters. Usually the two agree. That subject has the
lowest within-class scatter in its cohort and an unremarkable index, yet decodes
at kappa 0.86 within session and 0.05 across one.

With chronologically blocked instead of shuffled folds, four of the six transfer
failures keep their label (`notes/blocked_cv_check.py`).

For all 11 flagged subjects the baseline assigns at least 89% of test trials to one
class. `notes/confusion_check.py` prints the counts and the AUC of the LDA score,
which does not depend on where the decision threshold sits. This check is post hoc and
descriptive; it changes no classification.

## Running it

```bash
conda create -n bci python=3.11 && conda activate bci
pip install -r requirements.txt
python fetch_datasets.py --dataset lee2019_mi --plan    # size and file plan first
python Download.py                                      # 2a via moabb (~500 MB, cached)
```

**Verify before you trust.** `verify_refactor.py` re-runs 2a through the shared
pipeline and compares against the archived CSVs at full float precision. If it
does not pass, nothing the driver prints about any other dataset means anything.
`run_phase.py --probe` is the second gate: it loads a subject and checks the
registry's claims about sessions, classes, channels, sampling rate and trial
counts against the actual recording.

```bash
python verify_refactor.py
python run_phase.py --probe   --dataset bnci2015_001 --subjects 1
python run_phase.py --phase 1 --dataset bnci2015_001    # then 2, 3, 3b, 3g, 3h, 3q
```

Each phase writes a CSV that later phases and the figures read, so computation
happens once and plots redraw in seconds.

| Phase | What it does |
|---|---|
| `1` | CSP+LDA baseline, train on session one, test on session two |
| `2` | classDis, the classifier-free separability index |
| `3` | FBCSP and Riemannian MDM against the baseline |
| `3b` | paired permutation test on Δκ, FBCSP vs CSP (1000 permutations) |
| `3g` | within-session CV vs cross-session evaluation (the transfer gate) |
| `3h` | permutation test on MDM |
| `3i` | MDM after recentering each session to the identity |
| `3j` | recentered MDM, Riemannian Procrustes analysis and naive calibration, 10 labelled trials per class |
| `3m` | calibration curve, up to 30 trials per class from the test session |
| `3n`, `3o` | other separability and variability metrics against cross-session kappa |
| `3p` | Shallow ConvNet and EEGNet baselines (needs `requirements-deep.txt`) |
| `3q` | within-test-session CV (step 4) |

`notes/merge_3p.py` and `notes/merge_R9_tables.py` turn these into the supplementary
tables; `notes/label_order_check.py` tests whether class labels were grouped in runs.

The four original 2a scripts are kept unchanged and still produce the submitted
2a numbers directly: `phase1_baseline.py`, `phase2_separability.py`,
`phase3_stronger_methods.py`, `phase3b_permutation.py`.

Robustness. Each varies one thing and re-runs the test. These are 2a only, which
is a stated scope choice rather than an omission:

| Script | Axis varied |
|---|---|
| `phase1c_variants.py` | preprocessing variants A / B / C |
| `phase2b_estimator_robustness.py` | covariance estimator (OAS, Ledoit-Wolf, sample, correlation) |
| `phase3c_robustness.py` | 54 FBCSP hyperparameter combinations |
| `phase3d_eog.py` | average reference + EOG regression |
| `phase3e_avgref.py` | average reference, no EOG correction |
| `phase3f_regularization.py` | CSP regularization (`reg=None` vs `ledoit_wolf`) |
| `phase3g_within_session.py` | within-session CV vs cross-session evaluation |

Probes and checks (cheap diagnostics, not part of the main result):
`probe_rank.py` (rank loss and conditioning under average reference),
`probe_separability_invariance.py`, `probe_eog_reference.py`,
`count_artifacts_mat.py` (artifact counts, validated against Naeem et al. 2006),
`verify_separability_formula.py` (proves the formula as written equals the code),
`compare_classdis.py` (the pairwise and multiclass-centroid forms side by side),
`low_performer_rules.py` (applies every candidate selection criterion to every
cohort and prints what each one selects).

Figures: `elsevier_figs.py` draws the manuscript figures at the printed width the
journal specifies and refuses to write a PDF that came out any other size;
`plot_dataset.py` and `plot_cross_dataset.py` draw the per-cohort and pooled
versions for any registered dataset; `plot_phase*.py` are the earlier per-phase
diagnostics. Every figure reads its numbers from the CSVs at draw time, so a
figure cannot silently disagree with the analysis. The framework schematic is
supplied as a rendered file only (`figures/figure1_framework_jnm.pdf`); it
contains no data and its drawing script depends on a module kept private.

## Layout

```
.
├── *.py                  analysis, robustness, probe and plotting scripts
├── results/              every derived CSV. Source of every number reported in
│   │                     the manuscript. 2a sits at the top level for
│   │                     historical reasons; every other cohort has a folder
│   ├── bnci2015_001/
│   └── lee2019_mi/
├── permutation_nulls/    saved null distributions, one .npy per subject per
│   │                     setting. These take hours to regenerate, so they are
│   ├── bnci2015_001/     archived rather than recomputed
│   └── lee2019_mi/
└── figures/              PNG and PDF output
    ├── elsevier/         the manuscript figures at their printed widths
    ├── bnci2015_001/
    └── lee2019_mi/
```

Scripts are run from the repository root and read and write those folders by
relative path, so run them from here rather than from inside a subfolder.

Not included: the raw EEG (downloaded, not redistributed), the manuscript, and
private working notes.

## Reproducing a number

Every value reported in the manuscript is derived from the CSVs in `results/`.
To re-check one, load the relevant file directly:

```python
import pandas as pd
print(pd.read_csv("results/phase3b_permutation.csv"))                # 2a
print(pd.read_csv("results/lee2019_mi/phase3g_within_session.csv"))  # any other cohort
```

Cohen's κ is exact for these datasets because the classes are perfectly balanced
in every one of them, so κ = (accuracy − *c*) / (1 − *c*) with *c* the chance
level: 0.25 for the four-class cohort, 0.5 for the two two-class cohorts. A
difference of Δκ therefore corresponds to Δκ × (1 − *c*) × *N* additional correct
trials, with *N* the number of test trials: 288 for 2a, 200 for BNCI2015-001,
100 for Lee2019.

Permutation p-values are computed as (count + 1) / (permutations + 1), so with
1000 permutations the smallest attainable value is 0.000999. That floor matters:
a Bonferroni correction over all 54 subjects of the largest cohort would demand
0.000926, which no test at this permutation count can reach. The correction used
is over the flagged subjects, and the manuscript says so.

## Software

Python 3.11, MNE 1.12.1, pyriemann 0.11, scikit-learn 1.8.0, moabb 1.5.0.
Exact versions are hard-pinned in `requirements.txt`, deliberately: a `>=` floor
would let a future install produce different numbers while still reporting that
the environment was correct.

## Citation

If you use this code or the results in it, please cite the preprint:

> Zhong, P. L. (2026). *Diagnosing motor-imagery failure: a four-step
> framework*. Zenodo.
> https://doi.org/10.5281/zenodo.21538627

That DOI is the preprint **concept DOI**, which always resolves to the latest
version. To cite the archived software, use its concept DOI
https://doi.org/10.5281/zenodo.21537476; the Zenodo record for each release
carries its own version DOI if you need to pin one.

The datasets should be cited as:

> C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl, and G. Pfurtscheller,
> "BCI Competition 2008 – Graz data set A," Institute for Knowledge Discovery,
> Graz University of Technology, 2008.
>
> M. Tangermann et al., "Review of the BCI Competition IV,"
> *Frontiers in Neuroscience*, 6:55, 2012. doi:10.3389/fnins.2012.00055
>
> J. Faller, C. Vidaurre, T. Solis-Escalante, C. Neuper, and R. Scherer,
> "Autocalibration and recurrent adaptation: towards a plug and play online ERD-BCI,"
> *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 20:313-319,
> 2012. doi:10.1109/TNSRE.2012.2189584
>
> M.-H. Lee, O.-Y. Kwon, Y.-J. Kim, H.-K. Kim, Y.-E. Lee, J. Williamson,
> S. Fazli, and S.-W. Lee, "EEG dataset and OpenBMI toolbox for three BCI
> paradigms: an investigation into BCI illiteracy," *GigaScience*, 8:giz002,
> 2019. doi:10.1093/gigascience/giz002

## Licence

MIT. See `LICENSE`.
