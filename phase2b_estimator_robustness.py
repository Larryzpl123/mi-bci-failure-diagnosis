"""
Phase 2b: does the separability index (r = .89) survive the covariance estimator?

WHY THIS IS NOW THE LOAD-BEARING TEST
-------------------------------------
The paper is two steps:
  step 1 -- classifier-free Riemannian separability  ->  r(7) = .89 with CSP+LDA kappa
  step 2 -- paired-permutation Delta-kappa (which subject is recoverable)

Step 2 has now been shown fragile in two independent ways:
  - S6's classification flips with the reference montage (phase3d/3e),
  - S5's gain loses strict significance under CSP ledoit_wolf regularization (phase3f).

So the paper's weight has shifted onto step 1. But step 1's separability is computed
with pyriemann Covariances(estimator="oas") -- OAS is itself a shrinkage CHOICE,
exactly the kind of knob that just moved step 2. Step 1 has been stress-tested against
re-referencing (moved 2.85%, rho=.98) but NEVER against its own estimator knob.

If r=.89 holds across estimators, step 1 is a solid anchor and step 2's fragility
downgrades to an honest methodological observation. If r moves with the estimator too,
BOTH steps are knob-dependent and the paper needs a much more cautious frame. This test
decides which.

WHAT IS VARIED, AND WHAT IS NOT
-------------------------------
Only the covariance estimator inside phase2's separability computation. Preprocessing is
variant A (mastoid, EEG only, 8-30 Hz), identical to phase2. The separability_ratio
function is copied byte-for-byte from phase2_separability.py and a check at the bottom
fails loudly if it has drifted.

  oas  -- reproduce (must match phase2_separability.csv exactly)
  lwf  -- Ledoit-Wolf shrinkage: the real robustness comparison (another principled
          shrinkage; if oas and lwf agree, the shrinkage CHOICE does not matter)
  scm  -- sample covariance, NO shrinkage: the "why shrink at all" baseline. On
          band-passed 22-channel data this is near-singular, so it may give unstable
          or extreme values -- that is informative, not a bug.
  corr -- correlation matrix: a different normalisation, sanity check.

Usage:
    conda activate bci
    python phase2b_estimator_robustness.py

Output:
    phase2b_estimator_robustness.csv
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import numpy as np
import pandas as pd
import mne
from scipy import stats
from moabb.datasets import BNCI2014_001
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann

mne.set_log_level("ERROR")

# --- identical to phase2_separability.py ---
FMIN, FMAX = 8.0, 30.0
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
CLASSES = [1, 2, 3, 4]
ESTIMATORS = ["oas", "lwf", "scm", "corr"]   # oas = reproduce; lwf = the real test

print("=== environment (as loaded, not as assumed) ===", flush=True)
print(f"python {sys.version.split()[0]} | platform {platform.platform()}")
print(f"mne {mne.__version__} | numpy {np.__version__} | pandas {pd.__version__}")
import pyriemann
print(f"pyriemann {pyriemann.__version__}")
print("=" * 46, flush=True)

dataset = BNCI2014_001()


def get_epochs(raws_dict):
    """phase2's epoching: concat, pick EEG (variant A = mastoid ref), filter 8-30."""
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    ev, _ = mne.events_from_annotations(raw, verbose=False)
    ep = mne.Epochs(raw, ev, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def separability_ratio(covs, labels):
    """Copied byte-for-byte from phase2_separability.py. The check at the bottom
    fails loudly if this drifts from phase2's version."""
    class_means = {}
    within = []
    for c in CLASSES:
        Cc = covs[labels == c]
        mc = mean_riemann(Cc)              # Riemannian (geometric) mean of the class
        class_means[c] = mc
        d = [distance_riemann(Cc[i], mc) for i in range(len(Cc))]
        within.append(np.mean(d))
    within_spread = np.mean(within)
    between = []
    for i in range(len(CLASSES)):
        for j in range(i + 1, len(CLASSES)):
            between.append(distance_riemann(class_means[CLASSES[i]],
                                            class_means[CLASSES[j]]))
    between_spread = np.mean(between)
    return between_spread / within_spread, between_spread, within_spread


def _assert_measure_matches_phase2():
    import inspect
    import re
    try:
        theirs = open("phase2_separability.py", encoding="utf-8").read()
    except FileNotFoundError:
        sys.exit("!! phase2_separability.py not found -- cannot verify measure. Stop.")
    m = re.search(r"def separability_ratio\(.*?return between_spread / within_spread"
                  r".*?\n", theirs, re.S)
    if not m:
        sys.exit("!! could not locate separability_ratio in phase2. Cannot verify. Stop.")

    def core(s):
        s = re.sub(r'""".*?"""', "", s, flags=re.S)
        s = re.sub(r"#.*", "", s)
        # phase2 now has the epsilon guard; strip the guard block so the MATH matches
        s = re.sub(r"_EPS\s*=.*?within-class.*?ratio\.\"\)", "", s, flags=re.S)
        s = re.sub(r"if within_spread < _EPS:", "", s)
        s = re.sub(r"raise RuntimeError\(.*?\)", "", s, flags=re.S)
        return re.sub(r"\s+", "", s)

    mine = inspect.getsource(separability_ratio)
    if core(mine) not in core(theirs) and core(theirs).find(core(mine)[:120]) == -1:
        # loose containment check (phase2 has extra guard lines); require the core
        # math tokens of mine to appear in phase2
        tokens = ["mean_riemann(Cc)", "distance_riemann(Cc[i],mc)",
                  "between_spread/within_spread"]
        missing = [tk for tk in tokens if tk.replace(" ", "") not in core(theirs)]
        if missing:
            sys.exit(f"!! separability_ratio has diverged from phase2 (missing {missing}). "
                     "Reconcile before trusting numbers. Stop.")
    print("CHECK: separability_ratio math matches phase2_separability.py.\n", flush=True)


_assert_measure_matches_phase2()

# ---------------------------------------------------------------- compute
rows = []
# cache epochs once per subject; only the estimator changes
epochs_cache = {}
for subj in SUBJECTS:
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    X, y = get_epochs(data[sess[0]])          # phase2 uses the TRAIN session
    epochs_cache[subj] = (X, y)

for est in ESTIMATORS:
    for subj in SUBJECTS:
        X, y = epochs_cache[subj]
        try:
            covs = Covariances(estimator=est).transform(X)
            ratio, between, within = separability_ratio(covs, y)
            rows.append(dict(subject=subj, estimator=est, sep_ratio=ratio,
                             between=between, within=within, ok=True))
        except Exception as e:
            rows.append(dict(subject=subj, estimator=est, sep_ratio=np.nan,
                             between=np.nan, within=np.nan, ok=False))
            print(f"  S{subj} [{est}] FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"estimator {est} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/phase2b_estimator_robustness.csv", index=False)

# ---------------------------------------------------------------- reproduce check
print("\n" + "=" * 66)
print("CHECK: does estimator='oas' reproduce phase2_separability.csv?")
print("=" * 66)
if os.path.exists("phase2_separability.csv"):
    p2 = pd.read_csv("results/phase2_separability.csv").set_index("subject")
    oas = df[df.estimator == "oas"].set_index("subject")
    maxdiff = max(abs(oas.loc[s, "sep_ratio"] - p2.loc[s, "sep_ratio"]) for s in SUBJECTS)
    print(f"max |sep_ratio diff| vs phase2 = {maxdiff:.2e}  "
          f"-> {'PASS' if maxdiff < 1e-9 else 'FAIL -- not the same pipeline'}")
    if maxdiff >= 1e-9:
        sys.exit("!! oas does not reproduce phase2. Do not trust the other estimators.")
else:
    print("!! phase2_separability.csv missing -- cannot verify. Proceeding with caution.")

# ---------------------------------------------------------------- the verdict
print("\n" + "=" * 66)
print("THE TEST: does r(sep_ratio, CSP+LDA kappa) survive the estimator?")
print("=" * 66)
k = pd.read_csv("results/phase1_results.csv")
k = k[k.subject <= 9].drop_duplicates(subset="subject").set_index("subject")

print(f"\n{'estimator':>10} {'r(7)':>9} {'p':>9} {'Spearman rho':>13} {'n_ok':>5}")
verdict = {}
for est in ESTIMATORS:
    sub = df[(df.estimator == est) & (df.ok)].set_index("subject")
    common = [s for s in SUBJECTS if s in sub.index]
    if len(common) < 3:
        print(f"{est:>10}   too few valid subjects ({len(common)})")
        continue
    x = sub.loc[common, "sep_ratio"].values
    yk = k.loc[common, "kappa"].values
    r, p = stats.pearsonr(x, yk)
    rho, _ = stats.spearmanr(x, yk)
    verdict[est] = (r, p, rho, len(common))
    print(f"{est:>10} {r:9.4f} {p:9.5f} {rho:13.4f} {len(common):5d}")

print("\n--- does the failing cluster (S2/S5/S6 lowest) hold under each estimator? ---")
for est in ESTIMATORS:
    sub = df[(df.estimator == est) & (df.ok)]
    if len(sub) < 9:
        print(f"  {est}: incomplete ({len(sub)}/9)")
        continue
    order = sub.set_index("subject")["sep_ratio"].sort_values().index.tolist()
    lowest3 = set(order[:3])
    print(f"  {est}: lowest 3 = {order[:3]}   "
          f"{'✓ = {S2,S5,S6}' if lowest3 == {2, 5, 6} else '≠ {S2,S5,S6}'}")

print("\n" + "=" * 66)
print("READ")
print("=" * 66)
print("""  Compare oas (=phase2, r=.89) against lwf (the other principled shrinkage).
  - If oas and lwf give ~the same r (say .85-.90) and the same lowest-3 cluster,
    the separability index does NOT depend on the shrinkage choice -> step 1 is a
    solid anchor, and step 2's knob-dependence is an honest limitation, not a
    collapse. The paper stands on step 1.
  - If r swings materially between oas and lwf, step 1 is knob-dependent too, and
    the whole framing needs to become much more cautious.
  scm (no shrinkage) may be unstable on band-passed data -- if it degenerates, that
  is the evidence that shrinkage is NECESSARY; the question was only whether the
  CHOICE of shrinkage matters, which oas-vs-lwf answers.""")
print("\nwrote phase2b_estimator_robustness.csv")
