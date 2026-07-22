"""
count_artifacts_mat.py — count artifact-marked trials from the .mat files.

WHY THIS SUPERSEDES count_artifacts_gdf.py
------------------------------------------
moabb's BNCI2014_001 does not download the competition .gdf files. It downloads
the BNCI Horizon 2020 redistribution, which is MATLAB .mat:
    ~/mne_data/MNE-bnci-data/.../A01T.mat ...
The .gdf script found nothing because there are no .gdf. The .mat format carries
an explicit per-trial `artifacts` field (0 = clean, 1 = artifact), so this is
actually a cleaner source than the .gdf event 1023, and -- unlike the
competition .gdf -- the .mat also contains the true labels for the E session, so
per-class counts work for BOTH sessions.

WHAT THIS DOES AND DOES NOT DO
------------------------------
Counts. Reruns no analysis, excludes nothing, changes no result. Fills the gap
in explain.md §11.95.11 and gives the honest data description Methods/STS need.
It also reports what exclusion WOULD do to the 72/72/72/72 balance (because
kappa = (acc-.25)/.75 leans on it, §3.4) -- reports, does not exclude.

NOTHING ABOUT THE .mat LAYOUT IS ASSUMED
----------------------------------------
The BNCI 2a .mat stores `data` as a cell of runs, each run a struct with fields
like X, trial, y, artifacts, classes, fs. Field names and which runs carry motor
imagery are NOT assumed. STEP 2 prints the structure of one file BEFORE counting.
STEP 3 only counts runs that actually have both `y` and `artifacts` of equal
nonzero length; anything else is skipped and reported. A count that cannot come
back "field not found" is not a count.

Usage:
    conda activate bci
    python count_artifacts_mat.py

Output:
    artifact_counts_mat.csv
"""
import os
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import collections
import numpy as np
import pandas as pd
from scipy.io import loadmat
from moabb.datasets import BNCI2014_001

SUBJECTS = list(range(1, 10))
CLASSES = [1, 2, 3, 4]

print("=== environment (as loaded, not as assumed) ===", flush=True)
print(f"python  {sys.version.split()[0]}   platform {platform.platform()}")
print(f"numpy   {np.__version__}   pandas {pd.__version__}")
print("=" * 46, flush=True)

dataset = BNCI2014_001()


# ---------------------------------------------------------------- locate .mat
print("\n" + "=" * 66)
print("STEP 1: locate the .mat files")
print("=" * 66, flush=True)


def flatten(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from flatten(y)
    else:
        yield x


paths = {}
for subj in SUBJECTS:
    files = [str(p) for p in flatten(dataset.data_path(subj))]
    t = [f for f in files if f.endswith(".mat") and f"A0{subj}T" in os.path.basename(f)]
    e = [f for f in files if f.endswith(".mat") and f"A0{subj}E" in os.path.basename(f)]
    if t and e:
        paths[subj] = {"T": t[0], "E": e[0]}

print(f"subjects with both T and E .mat: {sorted(paths.keys())}")
if not paths:
    sys.exit("!! No .mat files located via dataset.data_path. Stop and inspect.")
print(f"example: {paths[min(paths)]['T']}")


def load_runs(mat_path):
    """Return the list of run-structs from a BNCI 2a .mat file."""
    m = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    data = m["data"]
    # `data` is usually an array of run structs; normalise to a python list
    if isinstance(data, np.ndarray):
        runs = list(data.ravel())
    else:
        runs = [data]
    return runs


def run_fields(run):
    return [f for f in dir(run) if not f.startswith("_")]


# ---------------------------------------------------------------- probe
print("\n" + "=" * 66)
print("STEP 2: structure of one .mat (S1 train), before any counting")
print("=" * 66, flush=True)

runs1 = load_runs(paths[min(paths)]["T"])
print(f"number of runs in the file: {len(runs1)}")
for i, r in enumerate(runs1):
    f = run_fields(r)
    y = getattr(r, "y", None)
    art = getattr(r, "artifacts", None)

    def n(a):
        return 0 if a is None else (np.atleast_1d(a).size)
    ny, na = n(y), n(art)
    yset = sorted(set(np.atleast_1d(y).tolist())) if ny else []
    print(f"  run {i}: fields={f}")
    print(f"          len(y)={ny} classes={yset}  len(artifacts)={na}  "
          f"n_artifact={int(np.sum(np.atleast_1d(art))) if na else 0}")

has_art = any(hasattr(r, "artifacts") for r in runs1)
has_y = any(hasattr(r, "y") for r in runs1)
print(f"\n>>> 'artifacts' field present? {has_art}   'y' field present? {has_y}")
if not (has_art and has_y):
    print("""
!! Missing 'artifacts' or 'y'. DO NOT read zeros below as "no artifacts".
!! Look at the field list printed above and adjust the field names, then rerun.
""", flush=True)


# ---------------------------------------------------------------- count
print("\n" + "=" * 66)
print("STEP 3: per-subject / per-session artifact counts")
print("=" * 66, flush=True)


def count_session(mat_path):
    per_total = collections.Counter()
    per_art = collections.Counter()
    n_runs_used = 0
    for r in load_runs(mat_path):
        y = getattr(r, "y", None)
        art = getattr(r, "artifacts", None)
        if y is None or art is None:
            continue
        y = np.atleast_1d(np.asarray(y)).astype(int).ravel()
        art = np.atleast_1d(np.asarray(art)).astype(int).ravel()
        if y.size == 0 or y.size != art.size:
            continue   # EOG/calibration run, or mismatched -> skip
        n_runs_used += 1
        for c in CLASSES:
            m = y == c
            per_total[c] += int(m.sum())
            per_art[c] += int((m & (art == 1)).sum())
    return per_total, per_art, n_runs_used


rows = []
for subj in sorted(paths):
    for label in ("T", "E"):
        per_tot, per_art, nru = count_session(paths[subj][label])
        n_total = sum(per_tot.values())
        n_art = sum(per_art.values())
        clean = {c: per_tot.get(c, 0) - per_art.get(c, 0) for c in CLASSES}
        clean_balanced = len(set(clean.values())) == 1
        rows.append(dict(
            subject=subj, session=label, runs_used=nru,
            n_trials=n_total, n_artifact=n_art,
            **{f"total_class_{c}": per_tot.get(c, 0) for c in CLASSES},
            **{f"art_class_{c}": per_art.get(c, 0) for c in CLASSES},
            **{f"clean_class_{c}": clean[c] for c in CLASSES},
            clean_balanced=clean_balanced,
        ))
        print(f"S{subj} {label}: {n_total} trials, {n_art} artifact "
              f"({100*n_art/n_total:.1f}%)  | clean per-class {clean}  "
              f"balanced={clean_balanced}", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/artifact_counts_mat.csv", index=False)

# ---------------------------------------------------------------- verdict
print("\n" + "=" * 66)
print("VERDICT")
print("=" * 66)
if df.n_trials.eq(0).all():
    print("Every session parsed to 0 trials -- the field parsing is wrong.\n"
          "See STEP 2 and fix before trusting anything.")
else:
    tot = int(df.n_artifact.sum())
    grand = int(df.n_trials.sum())
    print(f"total trials  : {grand}   (expected 18 x 288 = {18*288})")
    print(f"total artifact: {tot}  ({100*tot/grand:.1f}% of all trials)")
    print(f"per session   : min {df.n_artifact.min()}  "
          f"median {int(df.n_artifact.median())}  max {df.n_artifact.max()}")
    print("\nsubjects with the most artifact trials (train+eval):")
    by_subj = df.groupby("subject").n_artifact.sum().sort_values(ascending=False)
    for s, n in by_subj.head(4).items():
        print(f"  S{s}: {n}")

    all_bal = df.clean_balanced.all()
    print(f"\nwould classes stay 72/72/72/72 if artifacts were excluded? {all_bal}")
    if not all_bal:
        bad = df[~df.clean_balanced][["subject", "session"]].values.tolist()
        print(f"  -> exclusion UNBALANCES: {bad}")
        print("     On those, p_e != 0.25 and kappa = (acc-.25)/.75 would NOT hold\n"
              "     as stated (§3.4). Relevant ONLY if you exclude -- a separate call.")
    else:
        print("  -> even after exclusion every session is still balanced.")

    # is S5 -- the subject the paper turns on -- unusually clean or dirty?
    if 5 in df.subject.values:
        s5 = int(df[df.subject == 5].n_artifact.sum())
        print(f"\nS5 artifact trials (the subject the paper turns on): {s5}")
        print("  (context only. Whether S5's gain is real was tested by permutation,")
        print("   not by artifact count. This is just describing the data.)")

    print("\nThis is a count. It changes no result. Whether to exclude, and how to")
    print("report it, is a separate decision -- not made here.")

print("\nwrote artifact_counts_mat.csv")
