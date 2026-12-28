#!/usr/bin/env python3
"""
verify_refactor.py -- re-run Dataset 2a through the refactored pipeline and prove it
still produces the submitted numbers.

WHY THIS IS THE GATE
--------------------
test_refactor_equivalence.py proves the arithmetic is unchanged on synthetic input. It
cannot prove the LOADERS are unchanged: session ordering, run concatenation, channel
picking, the filter, the epoching and the resample branch all touch real recordings, and
those are where a refactor drifts. A drift there produces a complete set of plausible CSVs
and no error message.

    python verify_refactor.py                  # phases 1 and 2 (minutes)
    python verify_refactor.py --phase3         # adds phase 3 (slower)
    python verify_refactor.py --strict         # demand bit-identical, for diagnosis

WHY THE DEFAULT IS NOT BIT-IDENTICAL (a correction, 2026-07-30)
---------------------------------------------------------------
The first version of this script defaulted to tol=0 and printed "DRIFT DETECTED, do NOT
run any other dataset" on a difference of 5.551e-17. That number is exactly ONE UNIT IN
THE LAST PLACE of float64 at that magnitude. It is floating-point noise from a library or
BLAS difference, not a change in the analysis, and treating it as a failure is the same
cry-wolf error that makes a checker worth ignoring.

There is also a pre-existing 1-ULP inconsistency INSIDE the archived data itself:
    results/phase1_results.csv     S2 kappa = 0.27314814814814814  (0x1.17b425ed097b4p-2)
    results/phase2_separability.csv S2 kappa = 0.2731481481481481   (0x1.17b425ed097b3p-2)
Those are different floats, one ULP apart, because phase2 read phase1's CSV and rewrote
it. Harmless, but it means bit-identity across the archive was never achievable.

So the verdict is now tiered, and the tier that matters is the last one:
    EXACT        every value bit-identical
    ULP-NOISE    differences <= ULP_TOL units in the last place; nothing reportable moved
    DRIFT        a value changed at the precision the manuscript states, or a p-value
                 crossed the Bonferroni threshold
Only DRIFT is a failure. ULP-NOISE is reported in full so it is never invisible.

A VERSION MISMATCH IS THE PRIME SUSPECT
---------------------------------------
requirements.txt uses hard pins precisely because a library change can move a last bit.
This script now checks the loaded versions against those pins BEFORE comparing numbers,
because "your environment drifted" and "your refactor drifted" look identical in a diff
and have completely different fixes.
"""
import argparse
import re
import signal
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                  # noqa: E402
import bci_pipeline as P                                             # noqa: E402
import run_phase                                                     # noqa: E402

REF = "bnci2014_001"
ULP_TOL = 4          # differences up to this many ULPs are noise, not drift
REPORT_DP = 3        # the manuscript states values to 3 decimals


def ulp_distance(a, b):
    """How many representable float64 values lie between a and b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ia = np.where(a < 0, np.int64(np.iinfo(np.int64).min) - a.view(np.int64), a.view(np.int64))
    ib = np.where(b < 0, np.int64(np.iinfo(np.int64).min) - b.view(np.int64), b.view(np.int64))
    return np.abs(ia - ib)


def check_environment():
    """Compare loaded versions against requirements.txt. Returns list of mismatches."""
    req = Path("requirements.txt")
    if not req.exists():
        return ["requirements.txt not found; cannot verify the environment"]
    pins = {}
    for line in req.read_text().splitlines():
        line = line.split("#")[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([0-9A-Za-z.\-]+)$", line)
        if m:
            pins[m.group(1).lower().replace("-", "_")] = m.group(2)

    import importlib
    alias = {"scikit_learn": "sklearn"}
    out = []
    print("--- environment against requirements.txt pins ---")
    for name, want in sorted(pins.items()):
        mod = alias.get(name, name)
        try:
            got = importlib.import_module(mod).__version__
        except Exception:                                            # noqa: BLE001
            print(f"  ?     {name:<14} pinned {want:<10} NOT IMPORTABLE")
            continue
        same = (got == want)
        print(f"  {'ok   ' if same else 'DIFFER'} {name:<14} pinned {want:<10} loaded {got}")
        if not same:
            out.append(f"{name}: pinned {want}, loaded {got}")
    import sys as _s
    print(f"  ---   python         {_s.version.split()[0]}")
    print()
    return out


def compare(got, want, cols):
    """Column-by-column comparison keyed on subject."""
    lines, worst_tier = [], "EXACT"
    got = got.copy().sort_values("subject").reset_index(drop=True)
    want = want[want["subject"].notna()].drop_duplicates(subset="subject").copy()
    want["subject"] = want["subject"].astype(int)
    want = want.sort_values("subject").reset_index(drop=True)

    if len(got) != len(want):
        return "DRIFT", [f"  ROW COUNT {len(got)} != archived {len(want)}"]
    if not np.array_equal(got["subject"].to_numpy(), want["subject"].to_numpy()):
        return "DRIFT", ["  SUBJECT ORDER differs"]

    for col in cols:
        if col not in want.columns:
            lines.append(f"  ----  {col:<14} not in the archived CSV, skipped")
            continue
        a = got[col].to_numpy(dtype=float)
        b = want[col].to_numpy(dtype=float)
        if np.array_equal(a, b):
            lines.append(f"  EXACT {col:<14} all {len(a)} values bit-identical")
            continue
        ulps = ulp_distance(a, b)
        diff = np.abs(a - b)
        w = int(np.argmax(ulps))
        # does anything move at the precision the manuscript states?
        moved = np.round(a, REPORT_DP) != np.round(b, REPORT_DP)
        if moved.any():
            tier = "DRIFT"
            where = got["subject"].to_numpy()[moved].tolist()
            lines.append(f"  DRIFT {col:<14} changes at {REPORT_DP} dp for subjects {where}")
        elif ulps.max() <= ULP_TOL:
            tier = "ULP"
            lines.append(f"  ulp   {col:<14} max {int(ulps.max())} ULP "
                         f"(|diff| {diff.max():.3e}) at subject "
                         f"{int(got['subject'][w])}; nothing moves at {REPORT_DP} dp")
        else:
            tier = "DRIFT"
            lines.append(f"  DRIFT {col:<14} max {int(ulps.max())} ULP > tolerance {ULP_TOL} "
                         f"(|diff| {diff.max():.3e}) at subject {int(got['subject'][w])}")
        worst_tier = "DRIFT" if "DRIFT" in (worst_tier, tier) else \
                     ("ULP" if "ULP" in (worst_tier, tier) else "EXACT")
    return worst_tier, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail on anything but bit-identity. For diagnosis only.")
    ap.add_argument("--subjects", default=None)
    args = ap.parse_args()

    spec = bci_datasets.get(REF)
    subjects = list(spec.subjects)
    if args.subjects:
        subjects = []
        for part in args.subjects.split(","):
            if "-" in part:
                a, b = part.split("-")
                subjects += list(range(int(a), int(b) + 1))
            else:
                subjects.append(int(part))

    if P.RESAMPLE_HZ is not None and abs(P.RESAMPLE_HZ - spec.sfreq) > 1e-9:
        print(f"REFUSING TO RUN: RESAMPLE_HZ is {P.RESAMPLE_HZ} but 2a is {spec.sfreq} Hz.")
        print("The archived results were computed with no resampling.")
        return 2

    print("=" * 76)
    print("REFACTOR VERIFICATION -- Dataset 2a against the archived results")
    print("=" * 76)
    env_bad = check_environment()
    print(f"subjects        {subjects}")
    print(f"mode            {'STRICT (bit-identical)' if args.strict else f'<= {ULP_TOL} ULP is noise; drift = a change at {REPORT_DP} dp'}")
    print(f"resample        {P.RESAMPLE_HZ} Hz (skipped: 2a is already {spec.sfreq} Hz)")
    print()

    tmp = Path("results/_verify_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    tiers = {}

    print("--- phase 1: CSP+LDA baseline ---", flush=True)
    got1 = run_phase.phase1(spec, subjects, tmp)
    tiers["phase1"], lines = compare(got1, pd.read_csv("results/phase1_results.csv"),
                                     ["accuracy", "kappa", "n_train", "n_test"])
    print("\n".join(lines))
    print(f"phase 1: {tiers['phase1']}\n")

    print("--- phase 2: Riemannian separability ---", flush=True)
    got2 = run_phase.phase2(spec, subjects, tmp)
    tiers["phase2"], lines = compare(got2, pd.read_csv("results/phase2_separability.csv"),
                                     ["sep_ratio", "between", "within", "kappa"])
    print("\n".join(lines))
    print(f"phase 2: {tiers['phase2']}\n")

    r, p = run_phase._pearson(got2["sep_ratio"].to_numpy(), got2["kappa"].to_numpy())
    lo, hi = run_phase._fisher_ci(r, len(got2))
    print(f"recomputed r = {r:.4f}, p = {p:.5f}, 95% CI [{lo:.3f}, {hi:.3f}]")
    if len(subjects) == 9:
        r_ok = abs(r - 0.8881) < 5e-4 and abs(p - 0.00138) < 5e-5
        print(f"  {'ok   ' if r_ok else 'DRIFT'} matches the manuscript's r = .89, p = .0014")
        tiers["correlation"] = "EXACT" if r_ok else "DRIFT"
    print()

    if args.phase3:
        print("--- phase 3: FBCSP + MDM ---", flush=True)
        got3 = run_phase.phase3(spec, subjects, tmp)
        tiers["phase3"], lines = compare(
            got3, pd.read_csv("results/phase3_comparison.csv"),
            ["kappa_csp", "kappa_fbcsp", "kappa_mdm", "mdm_perm_p"])
        print("\n".join(lines))
        print(f"phase 3: {tiers['phase3']}\n")
    else:
        print("--- phase 3 skipped (pass --phase3 to include it) ---\n")

    worst = "DRIFT" if "DRIFT" in tiers.values() else \
            ("ULP" if "ULP" in tiers.values() else "EXACT")
    if args.strict and worst == "ULP":
        worst = "DRIFT"

    print("=" * 76)
    if worst == "EXACT":
        print("VERIFIED, BIT-IDENTICAL. The shared pipeline reproduces the submitted numbers.")
    elif worst == "ULP":
        print(f"VERIFIED. Differences are <= {ULP_TOL} ULP of float64 and nothing moves at")
        print(f"{REPORT_DP} decimal places, which is the precision the manuscript states.")
        print("This is floating-point noise, not a change in the analysis.")
        if env_bad:
            print("\nMost likely cause, and worth fixing anyway -- your environment does not")
            print("match requirements.txt:")
            for m in env_bad:
                print(f"    {m}")
            print("The pins exist so a last-bit change is traceable. Reinstall from them")
            print("before generating anything that will be archived.")
    else:
        print("DRIFT. A value changed at the precision the manuscript states, or a")
        print("subject count or ordering differs. Do NOT run another dataset until this")
        print("is resolved: a cross-dataset claim built on drifted code cannot separate")
        print("a dataset effect from a code bug.")
    print("=" * 76)
    print("\nresults/_verify_tmp/ holds the recomputed CSVs. Delete it: build_release.py")
    print("is allowlist-driven and fail-closed, and an unclassified file blocks the build.")
    if worst != "DRIFT":
        print("\nNext:")
        print("  python run_phase.py --probe --dataset bnci2015_001 --subjects 1")
        print("  caffeinate -is python run_phase.py --phase 3b --dataset bnci2015_001 "
              "--subjects 1 --n-perm 50")
    return 0 if worst != "DRIFT" else 1


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    sys.exit(main())
