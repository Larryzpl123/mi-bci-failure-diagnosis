"""
probe_rank.py — what is the actual numerical rank of the covariance under each
preprocessing variant, and does the Riemannian geometry still have a floor to
stand on?

WHY THIS EXISTS
---------------
probe_separability_invariance.py measured that average referencing pushes the
per-trial covariance condition number from ~1e4 to ~1e16, with some minimum
eigenvalues going NEGATIVE (-4.4e-27) -- the numerical signature of exact rank
deficiency. That killed the sentence "our index is invariant to re-referencing":
the affine-invariance theorem needs an INVERTIBLE map, and

    X -> (I - (1/n) 11') X

has rank n-1. It is not invertible. The theorem does not apply.

But two things were left as SPECULATION, and speculation is what this project
keeps getting burned by:

  1. I guessed variant C might be rank 22 - 1 (avg ref) - 3 (EOG regression) = 18,
     because EOG regression projects out the EOG-correlated subspace. That would
     make the "correct" preprocessing the MOST degenerate one. Never measured.
     Evidence for it: cond_raw hit exactly inf in 4/9 sessions for B but 6/9
     for C. Consistent with C being worse. Not proof.

  2. Whether OAS shrinkage leaves the shrunk matrices well-conditioned enough for
     log(lambda) to mean anything. min_eig_oas was reported but never max_eig_oas,
     so the OAS condition number was never computed. Without it, "OAS rescues it"
     is a hope, not a finding.

This measures both. No permutations. Minutes.

WHAT RANK MEANS HERE, AND WHY 'JUST COUNT ZEROS' IS WRONG
----------------------------------------------------------
A 22x22 covariance from 501 samples is generically full rank. Average referencing
removes exactly one dimension by construction. So the honest question is not "is
it singular" -- we know a projection was applied -- but HOW MANY dimensions were
removed, which is only answerable by looking at where the eigenvalue spectrum
falls off a cliff, not by testing lambda == 0 (floating point never gives exact
zeros; it gives 1e-28 and sometimes -4e-27).

So this reports:
  - numerical rank at several tolerances (numpy's default, and explicit ones)
  - the eigenvalue spectrum itself, normalised, so the cliff is visible
  - the size of the gap between consecutive eigenvalues -- a rank-k matrix shows
    a large ratio between eigenvalue k and k+1

Usage:
    conda activate bci
    python probe_rank.py

Output:
    probe_rank.csv
    probe_rank_spectra.csv
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import numpy as np
import pandas as pd
import mne
from moabb.datasets import BNCI2014_001
from mne.preprocessing import EOGRegression
from pyriemann.estimation import Covariances

mne.set_log_level("ERROR")

FMIN, FMAX = 8.0, 30.0
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
VARIANTS = ["A_original", "B_avgref", "C_avgref_eog"]

print(f"mne {mne.__version__} | numpy {np.__version__}", flush=True)
dataset = BNCI2014_001()


def load_variant(raws_dict, mode):
    """Same three regimes as the other probes, same order: transform on the full
    channel set, then pick EEG, then filter."""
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
    raw.pick(picks="eeg")
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    ev, _ = mne.events_from_annotations(raw, verbose=False)
    ep = mne.Epochs(raw, ev, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False)


def spectrum_facts(C):
    """Everything that can be said about one covariance's conditioning."""
    ev = np.linalg.eigvalsh(C)[::-1]          # descending
    ev_pos = np.clip(ev, 0, None)
    n = len(ev)

    # numpy's rank: tolerance = max_sv * max(M,N) * eps
    rank_np = int(np.linalg.matrix_rank(C))
    # explicit relative tolerances, so the answer is not one library's opinion
    rank_1e10 = int(np.sum(ev_pos > ev_pos[0] * 1e-10))
    rank_1e12 = int(np.sum(ev_pos > ev_pos[0] * 1e-12))

    # where does the spectrum fall off a cliff? largest consecutive ratio.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = ev_pos[:-1] / np.where(ev_pos[1:] > 0, ev_pos[1:], np.nan)
    cliff_at = int(np.nanargmax(ratios)) + 1 if np.any(np.isfinite(ratios)) else -1
    cliff_size = float(np.nanmax(ratios)) if np.any(np.isfinite(ratios)) else np.inf

    return dict(
        n_channels=n,
        rank_numpy=rank_np,
        rank_tol_1e10=rank_1e10,
        rank_tol_1e12=rank_1e12,
        min_eig=float(ev[-1]),
        n_negative_eig=int(np.sum(ev < 0)),
        cond=float(ev[0] / ev[-1]) if ev[-1] > 0 else np.inf,
        cliff_after_k=cliff_at,
        cliff_ratio=cliff_size,
    ), ev


rows, spectra = [], []
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    for mode in VARIANTS:
        X = load_variant(data[sess[0]], mode)      # TRAIN session, as phase2

        # raw covariance, no shrinkage, one trial -- the honest object
        f_raw, ev_raw = spectrum_facts(np.cov(X[0]))
        # what the pipeline actually feeds to the geometry
        C_oas = Covariances(estimator="oas").transform(X)[0]
        f_oas, ev_oas = spectrum_facts(C_oas)

        rows.append(dict(subject=subj, variant=mode,
                         **{f"raw_{k}": v for k, v in f_raw.items()},
                         **{f"oas_{k}": v for k, v in f_oas.items()}))
        for i, (a, b) in enumerate(zip(ev_raw, ev_oas)):
            spectra.append(dict(subject=subj, variant=mode, index=i + 1,
                                eig_raw=a, eig_oas=b,
                                eig_raw_norm=a / ev_raw[0],
                                eig_oas_norm=b / ev_oas[0]))
    print(f"S{subj} done", flush=True)

df = pd.DataFrame(rows)
sp = pd.DataFrame(spectra)
df.to_csv("results/probe_rank.csv", index=False)
sp.to_csv("results/probe_rank_spectra.csv", index=False)

# ---------------------------------------------------------------- 1
print("\n" + "=" * 76)
print("1. NUMERICAL RANK of the raw (unshrunk) covariance, 22 channels")
print("=" * 76)
r = df.groupby("variant")[["raw_rank_numpy", "raw_rank_tol_1e10",
                           "raw_rank_tol_1e12", "raw_n_negative_eig"]]
print(r.agg(["min", "max"]).to_string())
print("\n  per-variant rank distribution (numpy tolerance):")
for v in VARIANTS:
    vc = df[df.variant == v].raw_rank_numpy.value_counts().sort_index()
    print(f"    {v:<14} " + "  ".join(f"rank {k}: {n}/9" for k, n in vc.items()))

print("""
  EXPECTED IF MY GUESS WAS RIGHT:
    A -> 22   (nothing removed)
    B -> 21   (average reference removes exactly 1)
    C -> 18   (average reference 1, EOG regression up to 3 more)
  Read the actual numbers above against that. Where they disagree, the guess
  was wrong and the guess is what gets thrown away.""")

# ---------------------------------------------------------------- 2
print("\n" + "=" * 76)
print("2. WHERE THE SPECTRUM FALLS OFF -- the cliff, not the zero test")
print("=" * 76)
print(df.groupby("variant")[["raw_cliff_after_k", "raw_cliff_ratio"]]
      .agg(["mean", "min", "max"]).to_string())
print("\n  cliff_after_k = the index where consecutive eigenvalues drop the most.")
print("  A rank-k matrix should show its cliff right after eigenvalue k.")
print("\n  cliff position distribution:")
for v in VARIANTS:
    vc = df[df.variant == v].raw_cliff_after_k.value_counts().sort_index()
    print(f"    {v:<14} " + "  ".join(f"after {k}: {n}/9" for k, n in vc.items()))

# ---------------------------------------------------------------- 3
print("\n" + "=" * 76)
print("3. DOES OAS ACTUALLY RESCUE IT? (the number never computed before)")
print("=" * 76)
o = df.groupby("variant")[["oas_rank_numpy", "oas_cond", "oas_min_eig",
                           "oas_n_negative_eig"]].agg(["mean", "max"])
print(o.to_string())
print("""
  oas_cond is the condition number of the matrix the geodesic distance actually
  receives. This is the number that decides whether log(lambda) is meaningful.
    - if oas_cond is ~1e2-1e4 for ALL variants, OAS genuinely restores a
      well-posed problem and the ~3% residual drift is shrinkage bias, not
      numerical noise.
    - if oas_cond stays enormous for B/C, then the finite separability numbers
      are being produced by a badly conditioned log and their stability is luck.""")
for v in VARIANTS:
    s = df[df.variant == v]
    print(f"  {v:<14} oas rank {sorted(s.oas_rank_numpy.unique())}   "
          f"oas cond median {s.oas_cond.median():.3e}   "
          f"raw cond median {s.raw_cond.median():.3e}")

# ---------------------------------------------------------------- 4
print("\n" + "=" * 76)
print("4. THE SPECTRUM ITSELF (S5, train session, normalised to eigenvalue 1)")
print("=" * 76)
s5 = sp[(sp.subject == 5)]
piv = s5.pivot(index="index", columns="variant", values="eig_raw_norm")
with pd.option_context("display.float_format", lambda x: f"{x:11.3e}"):
    print(piv.to_string())
print("""
  Read down the columns. The row where B/C collapse by many orders of magnitude
  while A does not is the dimension the projection removed. Count those rows:
  that is the rank deficit, measured rather than assumed.""")

print("\nwrote probe_rank.csv, probe_rank_spectra.csv")
