#!/usr/bin/env python3
"""
compare_classdis.py -- report BOTH multiclass forms of classDis, and show whether the
correlation with decoding kappa is sensitive to the choice.

    python compare_classdis.py --dataset bnci2014_001          # the 4-class case
    python compare_classdis.py --dataset lee2019_mi            # a 2-class sanity check

WHY
---
The index this project has been calling a "separability index" is `classDis`, published by
Lotte and Jeunet (2018), J. Neural Eng. 15(4) 046030. For TWO classes their Eq. (6) is the
identical expression to bci_pipeline.separability_ratio(): a Riemannian distance between
class Frechet means over the mean within-class geodesic dispersion.

For MORE than two classes the paper's Eq. (7) is not what this project computes:

    ours   (pairwise)  :  mean_{i<j} dR(Cbar_i, Cbar_j)  /  mean_i sigma_i
    theirs (centroid)  :  sum_i dR(Cbar_i, Cbarbar)      /  sum_i sigma_i

with Cbarbar the Frechet mean OF THE CLASS MEANS. Only BCI IV 2a (four classes) is
affected; BNCI2015-001 and Lee2019 are two-class and the two forms are proportional there
(see the assertion below), so their correlations are identical by construction.

This script computes both on the same covariances, in one pass, and reports both
correlations with their Fisher intervals. If the two agree, the deviation is a footnote.
If they do not, that is a finding and the manuscript has to say which form it uses and why.

Writes results/<dataset>/phase2_classdis_variants.csv and prints a comparison table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                   # noqa: E402
import bci_pipeline as P                                              # noqa: E402
import run_phase as R                                                 # noqa: E402


# The estimator now lives in bci_pipeline.separability_ratio_centroid, so phase 2 and
# this script cannot drift apart. Keeping a second copy here would be exactly the
# two-implementations-of-one-fact problem the project's build scripts exist to stop.
classdis_centroid = P.separability_ratio_centroid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(bci_datasets.REGISTRY))
    ap.add_argument("--subjects", nargs="*", type=int, default=None)
    args = ap.parse_args()

    from pyriemann.estimation import Covariances
    spec = bci_datasets.get(args.dataset)
    ds = R._dataset(spec)
    subjects = args.subjects or list(range(1, spec.n_subjects + 1))

    rows = []
    for subj in subjects:
        d = R._prepare(spec, subj, ds)
        X, y = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)     # TRAIN session, as in phase 2
        covs = Covariances(estimator=P.COV_ESTIMATOR).transform(X)
        pair, b_p, w_p = P.separability_ratio(covs, y)
        cent, b_c, w_c = classdis_centroid(covs, y)
        rows.append(dict(subject=subj, sep_pairwise=pair, sep_centroid=cent,
                         between_pairwise=b_p, within_pairwise=w_p,
                         between_centroid=b_c, within_centroid=w_c))
        print(f"S{subj:>2}: pairwise={pair:.4f}  centroid={cent:.4f}", flush=True)

    df = pd.DataFrame(rows)

    # Two classes: Eq. (7) = dR(A,B) / (sigma_A + sigma_B) and Eq. (6) = dR(A,B) /
    # [(sigma_A + sigma_B)/2], so centroid == pairwise / 2 EXACTLY. If that fails on a
    # two-class dataset, one of the two implementations is wrong -- say so loudly rather
    # than reporting two numbers that quietly disagree.
    if spec.n_classes == 2:
        err = float(np.abs(df["sep_centroid"] * 2 - df["sep_pairwise"]).max())
        print(f"\n2-class identity check: max |2*centroid - pairwise| = {err:.3e}")
        if err > 1e-9:
            raise SystemExit("FAIL: the two forms are NOT proportional on a 2-class "
                             "dataset. They must be. Fix before using either number.")
        print("PASS -- the forms are proportional, so every correlation is identical.")

    p1 = pd.read_csv(Path(spec.out_dir) / "phase1_results.csv")
    p1 = p1[p1["subject"].notna()].drop_duplicates(subset="subject")
    p1["subject"] = p1["subject"].astype(int)
    m = df.merge(p1[["subject", "kappa", "accuracy"]], on="subject")
    out = Path(spec.out_dir) / "phase2_classdis_variants.csv"
    m.to_csv(out, index=False)
    print(f"\nwrote {out}")

    from scipy.stats import pearsonr, spearmanr
    print(f"\n{'form':<28} {'r':>8} {'p':>10} {'95% CI':>20} {'rho':>8}")
    stats = {}
    for col, lab in (("sep_pairwise", "pairwise (ours, as submitted)"),
                     ("sep_centroid", "centroid (Lotte & Jeunet Eq. 7)")):
        r, p = pearsonr(m[col], m["kappa"])
        rho = spearmanr(m[col], m["kappa"]).statistic
        lo, hi = R._fisher_ci(r, len(m))
        stats[col] = (r, lo, hi, rho)
        print(f"{lab:<28} {r:>8.4f} {p:>10.5f}  [{lo:>6.3f}, {hi:>6.3f}] {rho:>8.4f}")

    d_r = abs(stats['sep_pairwise'][0] - stats['sep_centroid'][0])
    print(f"\n|delta r| between the two forms = {d_r:.4f}")
    print(f"Spearman rho differs by         = "
          f"{abs(stats['sep_pairwise'][3] - stats['sep_centroid'][3]):.4f}")
    print("\nThe two Fisher intervals overlap almost entirely if the choice does not "
          "matter. LOOK at them; do not infer it from |delta r| alone.")
    print("Whatever you conclude, Methods must state WHICH form produced the reported r.")


if __name__ == "__main__":
    main()
