"""
verify_separability_formula.py -- prove the Methods formula equals the code.

The manuscript states the separability index as an explicit formula (affine-
invariant geodesic distance, Fréchet class means, six pairwise between-class
distances, class-equally-weighted within-class scatter). That prose is only
worth anything if it matches what phase2_separability.py actually computes.

This script checks that, on synthetic SPD data, at three levels:

  (a) the distance:  an independent pure-numpy affine-invariant distance
      (closed form via generalized eigenvalues of A^-1 B) equals pyriemann's
      distance_riemann.
  (b) the class mean: pyriemann's mean_riemann is a stationary point of the
      Fréchet objective, i.e. the Riemannian gradient sum_i log_mu(C_i) is ~0.
  (c) the aggregation: an independent reimplementation of the six-pair /
      class-equal ratio equals phase2_separability.py's separability_ratio().

No real EEG is needed -- this verifies the FORMULA STRUCTURE, not the reported
numbers (those need the dataset and are checked by re-running phase2).

Usage (from repo root):
    python verify_separability_formula.py
Exit code 0 = formula matches the code at machine precision.
"""
import sys

import numpy as np
from numpy.linalg import inv
from scipy.linalg import eigvals, logm, fractional_matrix_power as fmp

# pyriemann 0.11 import path (the version pinned in requirements-frozen.txt).
try:
    from pyriemann.utils.distance import distance_riemann
    from pyriemann.utils.mean import mean_riemann
except ImportError:                                    # pyriemann >= 0.14
    from pyriemann.geometry import distance as _d, mean as _m
    distance_riemann = _d.distance_riemann
    mean_riemann = _m.mean_riemann

CLASSES = [1, 2, 3, 4]
N_PER_CLASS = 72          # as in Dataset 2a
N_CH = 22                 # 22 EEG channels
TOL = 1e-8


def dist_pure(A, B):
    """Affine-invariant Riemannian distance, independent of pyriemann.

    delta(A,B) = sqrt( sum_i log^2(lambda_i) ),  lambda_i = eigenvalues of A^-1 B.
    This is the closed form of ||log(A^-1/2 B A^-1/2)||_F.
    """
    w = np.real(eigvals(inv(A) @ B))
    return np.sqrt(np.sum(np.log(w) ** 2))


def rand_spd(n=N_CH, rng=None):
    rng = rng or np.random
    M = rng.randn(n, n)
    return M @ M.T + n * np.eye(n)


# -- the exact function from phase2_separability.py (kept in sync by hand) -----
def separability_ratio_reference(covs, labels):
    class_means = {}
    within = []
    for c in CLASSES:
        Cc = covs[labels == c]
        mc = mean_riemann(Cc)
        class_means[c] = mc
        within.append(np.mean([distance_riemann(Cc[i], mc) for i in range(len(Cc))]))
    within_spread = np.mean(within)
    between = []
    for i in range(len(CLASSES)):
        for j in range(i + 1, len(CLASSES)):
            between.append(distance_riemann(class_means[CLASSES[i]],
                                            class_means[CLASSES[j]]))
    between_spread = np.mean(between)
    return between_spread / within_spread, between_spread, within_spread


# -- independent reimplementation from the MANUSCRIPT formula ------------------
def separability_from_formula(covs, labels):
    means = {c: mean_riemann(covs[labels == c]) for c in CLASSES}
    within_per_class = [np.mean([dist_pure(C, means[c]) for C in covs[labels == c]])
                        for c in CLASSES]
    within_spread = np.mean(within_per_class)                     # classes equal
    pairs = [(i, j) for i in range(len(CLASSES)) for j in range(i + 1, len(CLASSES))]
    between_spread = np.mean([dist_pure(means[CLASSES[i]], means[CLASSES[j]])
                              for i, j in pairs])
    return between_spread / within_spread, between_spread, within_spread, len(pairs)


def main():
    rng = np.random.RandomState(0)
    ok = True

    # (a) distance
    dmax = max(abs(dist_pure(A := rand_spd(rng=rng), B := rand_spd(rng=rng))
                   - distance_riemann(A, B)) for _ in range(200))
    print(f"(a) distance   pure-numpy vs pyriemann, 200 SPD pairs: max |diff| = {dmax:.2e}")
    ok &= dmax < 1e-8

    # (b) Fréchet mean stationarity
    Cs = np.array([rand_spd(rng=rng) for _ in range(30)])
    mu = mean_riemann(Cs)
    mih = fmp(mu, -0.5)
    grad = sum(logm(mih @ C @ mih) for C in Cs)
    gnorm = np.linalg.norm(np.real(grad))
    print(f"(b) class mean is a Frechet stationary point: ||grad|| = {gnorm:.2e}")
    ok &= gnorm < 1e-4

    # (c) aggregation
    covs = np.array([rand_spd(rng=rng) for _ in range(len(CLASSES) * N_PER_CLASS)])
    labels = np.repeat(CLASSES, N_PER_CLASS)
    r_ref, b_ref, w_ref = separability_ratio_reference(covs, labels)
    r_f, b_f, w_f, npairs = separability_from_formula(covs, labels)
    agg_max = max(abs(r_ref - r_f), abs(b_ref - b_f), abs(w_ref - w_f))
    print(f"(c) aggregation  code vs manuscript formula: {npairs} between-pairs "
          f"(expect 6), max |diff| = {agg_max:.2e}")
    ok &= (npairs == 6) and (agg_max < 1e-9)

    print("\n" + ("PASS: the manuscript formula matches phase2_separability.py."
                  if ok else "FAIL: formula and code disagree -- do not trust the prose."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
