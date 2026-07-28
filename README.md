# Diagnosing motor-imagery BCI failure

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21537476.svg)](https://doi.org/10.5281/zenodo.21537476)

Code and derived results for a study that asks whether a user's failure to
control a motor-imagery brain-computer interface is a **methodological** failure
(the information is in the signal but the decoder misses it) or a **neural**
failure (the recording carries too little discriminable structure for usable
control, and stronger decoders do not recover more).

Dataset: **BCI Competition IV Dataset 2a**, with nine subjects, four
motor-imagery classes, 22 EEG channels at 250 Hz, two sessions recorded on different days.
The raw data is not redistributed here; the download script fetches it.

## The two-step framework

1. **Classifier-free screen.** A separability index computed from the Riemannian
   geometry of per-trial covariance matrices: the ratio of between-class
   geodesic distance to within-class scatter. No classifier is trained. Across
   the nine subjects it correlates with CSP+LDA decoding performance at
   *r*(7) = .89, and that correlation is stable across four covariance
   estimators and across three preprocessing variants.
2. **Recoverability test.** For subjects the screen flags as low-separability,
   a paired permutation test asks whether switching to filter-bank CSP produces
   a per-subject gain larger than chance.

The screen alone cannot separate failure types, because the three worst
subjects cluster together. That is why the second step exists.

## An honest caveat, up front

The two steps are **not equally robust**. The separability index barely moves
under changes of reference, covariance estimator or artifact handling. The
recoverability test inherits CSP's sensitivity to those same choices, and one
subject changes category when eye artifacts are removed. Any claim about
"rescuing" a user has to state exactly how the signal was prepared. The
robustness scripts below exist to make that dependence visible rather than to
hide it.

## Running it

```bash
conda create -n bci python=3.11 && conda activate bci
pip install -r requirements.txt
python Download.py            # fetches Dataset 2a via moabb (~500 MB, cached)
```

Then, in order. Each script writes a CSV that later scripts and the figures
read, so computation happens once and plots redraw in seconds:

| Script | What it does |
|---|---|
| `phase1_baseline.py` | CSP+LDA baseline, train on session T, test on session E |
| `phase2_separability.py` | classifier-free Riemannian separability index |
| `phase3_stronger_methods.py` | FBCSP and Riemannian MDM against the baseline |
| `phase3b_permutation.py` | paired permutation test on Δκ (1000 permutations) |

Robustness. Each varies one thing and re-runs the permutation test:

| Script | Axis varied |
|---|---|
| `phase1c_variants.py` | preprocessing variants A / B / C |
| `phase2b_estimator_robustness.py` | covariance estimator (OAS, Ledoit-Wolf, sample, correlation) |
| `phase3c_robustness.py` | 54 FBCSP hyperparameter combinations |
| `phase3d_eog.py` | average reference + EOG regression |
| `phase3e_avgref.py` | average reference, no EOG correction |
| `phase3f_regularization.py` | CSP regularization (`reg=None` vs `ledoit_wolf`) |
| `phase3g_within_session.py` | within-session CV vs cross-session evaluation |

Probes (cheap diagnostics, not part of the main result):
`probe_rank.py` (rank loss and conditioning under average reference),
`probe_separability_invariance.py`, `probe_eog_reference.py`,
`count_artifacts_mat.py` (artifact counts, validated against Naeem et al. 2006).

Figures: `plot_figure1_framework.py` … `plot_figure4_nulls.py`, plus the
earlier `plot_phase*.py`. Every figure reads its numbers from the CSVs at draw
time, so a figure cannot silently disagree with the analysis.

## Layout

```
.
├── *.py                  analysis, robustness, probe and plotting scripts
├── results/              every derived CSV (per-subject results, robustness
│                         tables, probe output). Source of every number
│                         reported in the manuscript
├── permutation_nulls/    saved null distributions, one .npy per subject per
│                         setting. These take hours to regenerate, so they are
│                         archived rather than recomputed
└── figures/              PNG, PDF and TIFF output
```

Scripts are run from the repository root and read and write those folders by
relative path, so run them from here rather than from inside a subfolder.

Not included: the raw EEG (downloaded, not redistributed), the manuscript, and
private working notes.

## Reproducing a number

Every value reported in the manuscript is derived from the CSVs in `results/`.
To re-check one, load the relevant file directly. For example, the per-subject
permutation results:

```python
import pandas as pd
print(pd.read_csv("results/phase3b_permutation.csv"))
```

Cohen's κ is exact for this dataset because the four classes are perfectly
balanced (72 trials each), so κ = (accuracy − .25) / .75, and a difference of
Δκ corresponds to Δκ × .75 × 288 additional correct trials.

## Software

Python 3.11, MNE 1.12.1, pyriemann 0.11, scikit-learn 1.8.0, moabb.
Exact versions are pinned in `requirements.txt`.

## Citation

If you use this code or the results in it, please cite the preprint:

> Zhong, P. (2026). *Diagnosing Motor-Imagery BCI Failure: Separating
> Methodological from Neural Decoding Failure*. Zenodo.
> https://doi.org/10.5281/zenodo.21538627

That DOI is the preprint **concept DOI**, which always resolves to the latest
version (currently v2.0.0, https://doi.org/10.5281/zenodo.21552000).

To cite the archived software specifically, use its concept DOI
https://doi.org/10.5281/zenodo.21537476 (the v1.0.0 release has the version DOI
https://doi.org/10.5281/zenodo.21537477).

The dataset itself should be cited as:

> C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl, and G. Pfurtscheller,
> "BCI Competition 2008 – Graz data set A," Institute for Knowledge Discovery,
> Graz University of Technology, 2008.
>
> M. Tangermann et al., "Review of the BCI Competition IV,"
> *Frontiers in Neuroscience*, 6:55, 2012. doi:10.3389/fnins.2012.00055

## Licence

MIT. See `LICENSE`.
