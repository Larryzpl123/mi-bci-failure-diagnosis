#!/usr/bin/env python3
"""
test_audit_multidataset.py -- check that audit_manuscript.py's fact base really does
cover a second dataset, without needing a manuscript or any EEG data.

WHY
---
The multi-dataset extension is the kind of change that appears to work: the audit still
runs, still prints PASS lines, and would simply never look at results/bnci2015_001/. A
gate that silently narrows its own scope is worse than no gate, so this builds a fake
results tree with two datasets and asserts that both are discovered, that every fact from
the second one is labelled with its dataset key, and that the per-dataset constants
(Bonferroni alpha, trial counts) are derived from that dataset rather than from 2a.

    python test_audit_multidataset.py

Exit 0 = the fact base covers every dataset on disk.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def make_phase1(n_sub, n_test, seed):
    rng = np.random.default_rng(seed)
    acc = rng.uniform(0.45, 0.80, n_sub)
    return pd.DataFrame(dict(
        subject=np.arange(1, n_sub + 1), accuracy=acc,
        kappa=(acc - 0.25) / 0.75, n_train=n_test, n_test=n_test))


def make_phase2(p1, seed):
    rng = np.random.default_rng(seed)
    sep = p1["kappa"].to_numpy() * 1.2 + rng.normal(0, 0.03, len(p1))
    return pd.DataFrame(dict(
        subject=p1["subject"], sep_ratio=sep, between=sep * 2.2, within=np.full(len(p1), 2.2),
        kappa=p1["kappa"], accuracy=p1["accuracy"]))


def make_phase3(p1, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(
        subject=p1["subject"], kappa_csp=p1["kappa"],
        kappa_fbcsp=p1["kappa"] + rng.normal(0.02, 0.05, len(p1)),
        kappa_mdm=p1["kappa"] - rng.uniform(0, 0.1, len(p1)),
        mdm_perm_p=np.full(len(p1), 1 / 1001)))


def make_phase3b(p3, seed):
    d = p3["kappa_fbcsp"] - p3["kappa_csp"]
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(
        subject=p3["subject"], kappa_fbcsp=p3["kappa_fbcsp"], kappa_csp=p3["kappa_csp"],
        delta=d, p_fbcsp=1 / 1001, p_csp=1 / 1001,
        p_delta=rng.uniform(0.001, 0.9, len(p3)),
        null_delta_mean=0.001, null_delta_p95=0.1))


def build_tree(root):
    """2a in the legacy flat layout + a 12-subject dataset in results/bnci2015_001/."""
    res = root / "results"
    res.mkdir(parents=True)
    (root / "permutation_nulls").mkdir()
    (root / "permutation_nulls" / "bnci2015_001").mkdir()

    p1 = make_phase1(9, 288, 1)
    p1.to_csv(res / "phase1_results.csv", index=False)
    p2 = make_phase2(p1, 2)
    p2.to_csv(res / "phase2_separability.csv", index=False)
    p3 = make_phase3(p1, 3)
    p3.to_csv(res / "phase3_comparison.csv", index=False)
    p3b = make_phase3b(p3, 4)
    p3b.to_csv(res / "phase3b_permutation.csv", index=False)
    for s in p1["subject"]:
        np.save(root / "permutation_nulls" / f"perm_null_delta_S{s}.npy",
                np.random.default_rng(s).normal(0, 0.05, 1000))

    d2 = res / "bnci2015_001"
    d2.mkdir()
    q1 = make_phase1(12, 200, 11)
    q1.to_csv(d2 / "phase1_results.csv", index=False)
    make_phase2(q1, 12).to_csv(d2 / "phase2_separability.csv", index=False)
    q3 = make_phase3(q1, 13)
    q3.to_csv(d2 / "phase3_comparison.csv", index=False)
    make_phase3b(q3, 14).to_csv(d2 / "phase3b_permutation.csv", index=False)
    for s in q1["subject"]:
        np.save(root / "permutation_nulls" / "bnci2015_001" / f"perm_null_delta_S{s}.npy",
                np.random.default_rng(100 + s).normal(0, 0.05, 1000))

    # a directory that must be IGNORED
    (res / "_verify_tmp").mkdir()
    p1.to_csv(res / "_verify_tmp" / "phase1_results.csv", index=False)
    return p1, q1


def case(name, ok):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return ok


def main():
    here = Path(__file__).resolve().parent
    tmp = Path(tempfile.mkdtemp(prefix="audit_mds_"))
    ok = True
    try:
        p1, q1 = build_tree(tmp)
        for f in ("audit_manuscript.py", "bci_datasets.py"):
            shutil.copy2(here / f, tmp / f)
        import os
        os.chdir(tmp)
        sys.path.insert(0, str(tmp))
        import importlib
        audit = importlib.import_module("audit_manuscript")

        print("=" * 72)
        print("MULTI-DATASET FACT BASE")
        print("=" * 72)

        found = audit.discover_datasets()
        keys = [k for k, _, _ in found]
        print(f"\ndiscovered: {keys}")
        ok &= case("2a found under the legacy flat layout",
                   ("bnci2014_001", Path("results"), True) in found)
        ok &= case("second dataset found under results/<key>/", "bnci2015_001" in keys)
        ok &= case("results/_verify_tmp/ ignored", "_verify_tmp" not in keys)

        facts, D = audit.load_facts()
        print(f"\n{len(facts)} distinct numeric string forms in the fact base")
        ok &= case("both datasets in D['_ds']", set(D["_ds"]) == {"bnci2014_001",
                                                                 "bnci2015_001"})

        labels = [l for v in facts.values() for l in v]
        n_tagged = sum(1 for l in labels if "[bnci2015_001]" in l)
        print(f"{n_tagged} labels tagged [bnci2015_001]")
        ok &= case("second dataset's facts are labelled with its key", n_tagged > 40)
        ok &= case("2a's facts stay unlabelled (anchor_claims depends on this)",
                   any(l == "S1 phase1 kappa" for l in labels))

        # per-dataset Bonferroni, not 2a's
        a9, a12 = 0.05 / 9, 0.05 / 12
        got9 = any("Bonferroni alpha" == l for l in labels)
        got12 = any("Bonferroni alpha [bnci2015_001]" == l for l in labels)
        ok &= case("2a alpha = .05/9 present", got9)
        ok &= case("dataset 2 alpha = .05/12 present, separately", got12)
        ok &= case(f"the two alphas differ ({a9:.5f} vs {a12:.5f})", a9 != a12)

        # trial counts must come from n_test, not a hardcoded 288
        ok &= case("dataset 2 uses its own n_test (200, not 288)",
                   D["_ds"]["bnci2015_001"]["n_test"] == 200)
        ok &= case("2a still reports n_test 288",
                   D["_ds"]["bnci2014_001"]["n_test"] == 288)

        # a correct-trial count derived from dataset 2 must resolve
        s1_correct = round(q1.loc[0, "accuracy"] * 200)
        ok &= case(f"dataset 2 correct-trial count {s1_correct} is a known fact",
                   str(s1_correct) in facts)

        # whitelist grew with dataset-2 design constants
        ok &= case("WHITELIST picked up 12 (subjects) and 200 (trials)",
                   "12" in audit.WHITELIST and "200" in audit.WHITELIST)

        # anchor_claims must still be callable on the legacy frames
        ok &= case("D still carries the legacy 2a frames for anchor_claims",
                   all(D.get(k) is not None for k in ("p1", "p2", "p3b")))

        # restricting works
        f2, D2 = audit.load_facts(["bnci2015_001"])
        ok &= case("--datasets restricts the fact base",
                   set(D2["_ds"]) == {"bnci2015_001"})

        print("\n" + "=" * 72)
        print("MULTI-DATASET FACT BASE OK" if ok else "SOMETHING IS NOT COVERED")
        print("=" * 72)
    finally:
        import os
        os.chdir(here)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
