#!/usr/bin/env python3
"""
test_refactor_equivalence.py -- prove the refactor did not change the math.

WHY THIS EXISTS
---------------
This paper's entire subject is a pipeline that reports "fine" while the results have
changed. Refactoring four phase scripts into a shared module is exactly the operation that
produces that failure: everything still runs, every CSV still gets written, and one number
is quietly different. "The code ran" is not "it found the right answer."

So this file re-implements the ORIGINAL functions verbatim, from the submitted scripts,
and asserts that the refactored versions agree with them to the last bit on inputs where
both are defined. It needs no EEG data and no network, so there is no excuse not to run it.

    python test_refactor_equivalence.py

Exit 0 = the refactor is arithmetically identical on 2a-shaped input.

WHAT THIS DOES *NOT* PROVE
--------------------------
That the loaders agree. epoch_band's resampling branch and the session-key policy touch
real recordings and cannot be checked here. verify_refactor.py does that, on 2a, against
the archived CSVs. Run both.
"""
import sys
import numpy as np

sys.path.insert(0, ".")
import bci_pipeline as P                                             # noqa: E402


# ---------------------------------------------------------------------------
# The ORIGINAL implementation, copied verbatim out of phase2_separability.py
# (submitted version). Do not tidy it. Its value is that it is unchanged.
# ---------------------------------------------------------------------------
ORIG_CLASSES = [1, 2, 3, 4]


def separability_ratio_ORIGINAL(covs, labels):
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.distance import distance_riemann
    class_means = {}
    within = []
    for c in ORIG_CLASSES:
        Cc = covs[labels == c]
        mc = mean_riemann(Cc)
        class_means[c] = mc
        d = [distance_riemann(Cc[i], mc) for i in range(len(Cc))]
        within.append(np.mean(d))
    within_spread = np.mean(within)
    between = []
    for i in range(len(ORIG_CLASSES)):
        for j in range(i + 1, len(ORIG_CLASSES)):
            between.append(distance_riemann(class_means[ORIG_CLASSES[i]],
                                            class_means[ORIG_CLASSES[j]]))
    between_spread = np.mean(between)
    _EPS = 1e-12
    if within_spread < _EPS:
        raise RuntimeError("within_spread collapsed")
    return between_spread / within_spread, between_spread, within_spread


def perm_pvalue_ORIGINAL(null, observed, n_perm):
    return (np.sum(null >= observed) + 1) / (n_perm + 1)


# ---------------------------------------------------------------------------
def make_spd(rng, n_trials, n_ch, n_times, offset=0.0):
    """Trial covariances shaped like 2a's: 22 channels, ~500 samples, full rank."""
    X = rng.standard_normal((n_trials, n_ch, n_times))
    X[:, 0, :] += offset          # give the class a direction so it is separable
    return np.einsum("kct,kdt->kcd", X, X) / n_times


def case(name, ok):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return ok


def main():
    rng = np.random.default_rng(20260730)
    all_ok = True
    print("=" * 72)
    print("REFACTOR EQUIVALENCE")
    print("=" * 72)

    # --- 1. Four classes, 2a-shaped: refactor must be BIT-IDENTICAL ---------
    print("\n[1] separability_ratio, 4 classes, 22 ch x 501 samples (2a shape)")
    for trial in range(5):
        covs, labels = [], []
        for ci, c in enumerate([1, 2, 3, 4]):
            C = make_spd(rng, 72, 22, 501, offset=0.35 * ci)
            covs.append(C)
            labels.append(np.full(72, c))
        covs = np.concatenate(covs)
        labels = np.concatenate(labels)

        o = separability_ratio_ORIGINAL(covs, labels)
        n = P.separability_ratio(covs, labels)
        exact = all(a == b for a, b in zip(o, n))
        all_ok &= case(f"replicate {trial}: ratio {n[0]:.12f} "
                       f"{'== original exactly' if exact else '!= ORIGINAL'}", exact)

    # --- 2. Explicit classes argument must match derived ---------------------
    print("\n[2] classes= argument agrees with the derived class set")
    a = P.separability_ratio(covs, labels)
    b = P.separability_ratio(covs, labels, classes=[1, 2, 3, 4])
    all_ok &= case("explicit [1,2,3,4] == derived", a == b)

    # --- 3. Shuffled label ORDER must not change the answer -----------------
    # The original iterated ORIG_CLASSES in a fixed order; the refactor uses
    # np.unique, which is sorted. Confirm order-independence so the two cannot
    # diverge because of iteration order.
    print("\n[3] order independence")
    perm = rng.permutation(len(labels))
    c2, l2 = covs[perm], labels[perm]
    all_ok &= case("row-permuted input gives the same ratio",
                   np.isclose(P.separability_ratio(c2, l2)[0], a[0], rtol=0, atol=1e-12))

    # --- 4. Two classes: the case the ORIGINAL would have got wrong ---------
    print("\n[4] two classes, 13 ch x 501 samples (BNCI2015_001 shape)")
    covs2, labels2 = [], []
    for ci, c in enumerate([1, 2]):
        C = make_spd(rng, 100, 13, 501, offset=0.4 * ci)
        covs2.append(C)
        labels2.append(np.full(100, c))
    covs2 = np.concatenate(covs2)
    labels2 = np.concatenate(labels2)

    r2 = P.separability_ratio(covs2, labels2)
    all_ok &= case(f"refactor returns a finite ratio ({r2[0]:.6f})", np.isfinite(r2[0]))

    # the between term with 2 classes must be exactly the single pairwise distance
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.distance import distance_riemann
    m1 = mean_riemann(covs2[labels2 == 1])
    m2 = mean_riemann(covs2[labels2 == 2])
    all_ok &= case("between term == the single pairwise geodesic distance",
                   r2[1] == distance_riemann(m1, m2))

    # and the ORIGINAL must fail, which is the whole reason for the change
    try:
        separability_ratio_ORIGINAL(covs2, labels2)
        all_ok &= case("ORIGINAL fails on 2-class input (it must)", False)
    except Exception as e:                                           # noqa: BLE001
        all_ok &= case(f"ORIGINAL fails on 2-class input as expected "
                       f"({type(e).__name__})", True)

    # --- 5. Guards -----------------------------------------------------------
    print("\n[5] guards fail loudly")
    try:
        P.separability_ratio(covs2, np.ones(len(labels2)))
        all_ok &= case("single-class input raises", False)
    except RuntimeError:
        all_ok &= case("single-class input raises RuntimeError", True)

    try:
        P.separability_ratio(covs, labels, classes=[1, 2, 3, 4, 9])
        all_ok &= case("absent class raises", False)
    except RuntimeError:
        all_ok &= case("class with no trials raises RuntimeError", True)

    # --- 6. p-value formula ---------------------------------------------------
    print("\n[6] perm_pvalue matches the original formula")
    null = rng.standard_normal(1000) * 0.05
    ok = True
    for obs in (-0.2, 0.0, 0.05, 0.264, 5.0):
        ok &= (P.perm_pvalue(null, obs, 1000) == perm_pvalue_ORIGINAL(null, obs, 1000))
    all_ok &= case("identical across 5 observed values", ok)
    all_ok &= case("floor is 1/1001 = .000999",
                   abs(P.perm_pvalue(null, 99.0, 1000) - 1 / 1001) < 1e-15)

    # --- 7. Bonferroni --------------------------------------------------------
    print("\n[7] Bonferroni threshold")
    all_ok &= case("2a: .05/9 == .005555...",
                   abs(P.bonferroni_alpha(9) - 0.05 / 9) < 1e-18)
    all_ok &= case("12 subjects: .05/12", abs(P.bonferroni_alpha(12) - 0.05 / 12) < 1e-18)

    # --- 8. Constants unchanged from the submitted scripts -------------------
    print("\n[8] global constants match the submitted scripts")
    expected = dict(FMIN=8.0, FMAX=30.0, TMIN=0.5, TMAX=2.5, N_CSP_SINGLE=6,
                    N_CSP_FB=4, K_BEST=8, N_PERM=1000, SEED=0, COV_ESTIMATOR="oas")
    for k, v in expected.items():
        all_ok &= case(f"{k} == {v!r}", getattr(P, k) == v)
    all_ok &= case("BANDS == the 7 sub-bands from phase3b",
                   P.BANDS == [(4, 8), (8, 12), (12, 16), (16, 20),
                               (20, 24), (24, 28), (28, 32)])

    print("\n" + "=" * 72)
    print("ALL EQUIVALENCE TESTS PASSED" if all_ok else "SOMETHING CHANGED -- DO NOT USE")
    print("=" * 72)
    if all_ok:
        print("\nStill required before trusting any dataset-2 number:")
        print("  python verify_refactor.py          (re-runs 2a against the archived CSVs)")
        print("  python run_phase.py --probe --dataset bnci2015_001 --subjects 1")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
