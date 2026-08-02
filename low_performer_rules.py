#!/usr/bin/env python3
"""
low_performer_rules.py -- apply every candidate low-performer criterion to every dataset,
and show what each one actually selects.

WHY THIS EXISTS
---------------
Hard rule 10: ONE criterion, applied to ALL datasets, stated in Methods. Right now the
registry has (2,5,6) for 2a and (8,10,11,12) for BNCI2015-001, chosen by two different
rules. That is the last thing blocking the multi-dataset write-up.

This script does not choose. It prints what each candidate costs, including the number
that actually decides whether the choice matters at all: what happens to the headline
correlation when the selected subjects are removed. If r is stable across every candidate,
the criterion is a presentation choice and can be defended as such in one sentence. If r
moves, the criterion is a result-shaping decision and has to be pre-committed and argued.

    python low_performer_rules.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

DATASETS = [
    # key, phase1 path, phase2 path, n_classes, currently-declared low performers
    ("bnci2014_001", "phase1_results.csv", "phase2_separability.csv", 4, (2, 5, 6)),
    ("bnci2015_001", "bnci2015_001/phase1_results.csv",
     "bnci2015_001/phase2_separability.csv", 2, (8, 10, 11, 12)),
    ("lee2019_mi", "lee2019_mi/phase1_results.csv",
     "lee2019_mi/phase2_separability.csv", 2, None),
]


def kappa_at(acc, n_classes):
    """Chance-corrected: kappa = (acc - 1/C) / (1 - 1/C). Derivation, not a constant."""
    chance = 1.0 / n_classes
    return (acc - chance) / (1.0 - chance)


# ---------------------------------------------------------------------------
# the candidate rules. Each takes the sorted kappa Series and returns a subject set.
# ---------------------------------------------------------------------------
def rule_acc70(df, n_classes):
    """Below 70% accuracy. The criterion already used for BNCI2015-001."""
    return set(df.loc[df["kappa"] < kappa_at(0.70, n_classes), "subject"])


def rule_kappa_below_030(df, n_classes):
    """kappa < .30, the tightest fixed threshold that reproduces 2a's published (2,5,6)."""
    return set(df.loc[df["kappa"] < 0.30, "subject"])


def rule_largest_gap(df, n_classes):
    """
    Sort by kappa, cut at the single largest gap between consecutive subjects, call
    everything below it low-performing. Data-driven, no free parameter, but the cut moves
    with the data -- which is the objection to it.
    """
    s = df.sort_values("kappa").reset_index(drop=True)
    gaps = s["kappa"].diff().to_numpy()[1:]           # gap i is between rank i-1 and i
    cut = int(np.argmax(gaps)) + 1                    # index of first ABOVE the cut
    return set(s.loc[:cut - 1, "subject"])


def rule_chance_ci(df, n_classes):
    """
    Not distinguishable from chance: kappa at or below 0. A subject the pipeline cannot
    separate at all is a different object from a subject it separates weakly, and this is
    the only cut of the four that is defined without reference to the observed spread.
    """
    return set(df.loc[df["kappa"] <= 0.0, "subject"])


RULES = [
    ("<70% accuracy", rule_acc70),
    ("kappa < .30", rule_kappa_below_030),
    ("largest gap", rule_largest_gap),
    ("kappa <= 0 (at chance)", rule_chance_ci),
]


def fisher_ci(r, n, alpha=0.05):
    if n < 4:
        return (float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - alpha / 2)
    return tuple(np.tanh([z - crit * se, z + crit * se]))


def main():
    print("=" * 92)
    print("CANDIDATE LOW-PERFORMER CRITERIA, APPLIED TO EVERY DATASET")
    print("=" * 92)
    print("kappa thresholds are DERIVED from the accuracy criterion, not assumed:")
    for c in (2, 4):
        print(f"   {c} classes: kappa = (0.70 - 1/{c}) / (1 - 1/{c}) "
              f"= ({0.70:.2f} - {1/c:.2f}) / {1-1/c:.2f} = {kappa_at(0.70, c):.3f}")
    print()

    loaded = []
    for key, p1, p2, ncls, declared in DATASETS:
        f1, f2 = ROOT / p1, ROOT / p2
        if not f1.exists():
            print(f"  SKIP {key}: {f1} not found")
            continue
        d1 = pd.read_csv(f1)
        d2 = pd.read_csv(f2) if f2.exists() else None
        loaded.append((key, d1, d2, ncls, declared))

    # ---- what each rule selects ------------------------------------------
    for key, d1, d2, ncls, declared in loaded:
        n = len(d1)
        ks = d1.sort_values("kappa")
        print("-" * 92)
        print(f"{key}   n = {n}, {ncls} classes   "
              f"kappa range {ks['kappa'].min():.3f} .. {ks['kappa'].max():.3f}, "
              f"median {ks['kappa'].median():.3f}")
        if declared is not None:
            print(f"   registry currently declares: {sorted(declared)}")
        print(f"   {'rule':<24} {'n selected':>10}  {'% of set':>8}  subjects")
        for name, fn in RULES:
            sel = sorted(fn(d1, ncls))
            pct = 100.0 * len(sel) / n
            mark = ""
            if declared is not None and set(sel) == set(declared):
                mark = "   <-- reproduces the declared set"
            shown = str(sel) if len(sel) <= 14 else str(sel[:14])[:-1] + f", ... +{len(sel)-14}]"
            print(f"   {name:<24} {len(sel):>10}  {pct:>7.1f}%  {shown}{mark}")
        print()

    # ---- does the choice move the headline number? -----------------------
    print("=" * 92)
    print("DOES THE CHOICE MOVE THE RESULT? r(separability, kappa) WITH THOSE SUBJECTS REMOVED")
    print("=" * 92)
    print("If r is stable across rules, the criterion is presentation. If it moves, it is")
    print("a result-shaping decision and has to be pre-committed, not picked afterwards.")
    print()
    for key, d1, d2, ncls, declared in loaded:
        if d2 is None:
            print(f"  {key}: no phase2 file, skipped")
            continue
        m = d1.merge(d2, on="subject", suffixes=("", "_p2"))
        col = next((c for c in m.columns
                    if c.lower() in ("sep_ratio", "separability", "ratio", "index")
                    or "separab" in c.lower()), None)
        if col is None:
            print(f"  {key}: could not find the separability column in "
                  f"{list(d2.columns)}")
            continue
        kcol = "kappa" if "kappa" in m.columns else "kappa_p2"
        r_all, p_all = stats.pearsonr(m[col], m[kcol])
        lo, hi = fisher_ci(r_all, len(m))
        print(f"{key}   (separability column: {col!r})")
        print(f"   {'subset':<26} {'n':>4}  {'r':>7}  {'p':>9}  95% CI")
        print(f"   {'ALL SUBJECTS':<26} {len(m):>4}  {r_all:>7.3f}  {p_all:>9.5f}  "
              f"[{lo:.3f}, {hi:.3f}]")
        for name, fn in RULES:
            sel = fn(d1, ncls)
            sub = m[~m["subject"].isin(sel)]
            if len(sub) < 4:
                print(f"   {'minus ' + name:<26} {len(sub):>4}   n too small")
                continue
            r, p = stats.pearsonr(sub[col], sub[kcol])
            lo2, hi2 = fisher_ci(r, len(sub))
            print(f"   {'minus ' + name:<26} {len(sub):>4}  {r:>7.3f}  {p:>9.5f}  "
                  f"[{lo2:.3f}, {hi2:.3f}]   delta r = {r - r_all:+.3f}")
        print()


if __name__ == "__main__":
    main()
