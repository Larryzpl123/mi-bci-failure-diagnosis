"""
Prediction counts behind the cross-session CSP-LDA kappas of the Step-2 flagged subjects.

WHY. 6 of the 10 flagged Lee2019 subjects have a cross-session kappa of exactly 0.00, which suggests that the
classifier assigns every test trial to one class (added 2026-12-28).
This script prints how many test trials went to each class, and the AUC of the LDA decision value, which does not
depend on where the decision threshold sits. AUC near 0.5: the training-session features do not separate the test
classes at all. AUC well above 0.5 with a kappa near 0: they do, but the threshold has shifted.

POST HOC and descriptive. It uses test labels for the AUC, changes no classification and is not a test.
SELF-CHECK: kappa must reproduce the stored cross_kappa_csp to 1e-9 or the script stops.
Writes results/<key>/confusion_check.csv.

Run on the Mac, repo root, bci-rev env:
    python notes/confusion_check.py --dataset bnci2015_001
    python notes/confusion_check.py --dataset lee2019_mi
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bci_datasets            # noqa: E402
import bci_pipeline as P       # noqa: E402
import run_phase as R          # noqa: E402


def main():
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    P.preflight()
    spec = bci_datasets.get(a.dataset)
    if spec.n_classes != 2:
        raise SystemExit("two-class datasets only")
    out_dir = Path(spec.out_dir)
    g = pd.read_csv(out_dir / "phase3g_within_session.csv").set_index("subject")
    ds = R._dataset(spec)
    rows = []
    for s in [int(v) for v in g.index[R._gate_mask(g)]]:
        d = R._prepare(spec, s, ds)
        Xtr, ytr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
        Xte, yte = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
        csp = CSP(n_components=P.N_CSP_SINGLE, reg=None, log=True).fit(Xtr, ytr)
        lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr), ytr)
        F = csp.transform(Xte)
        pred = lda.predict(F)
        k = cohen_kappa_score(yte, pred)
        if abs(k - float(g.loc[s, "cross_kappa_csp"])) >= 1e-9:
            raise SystemExit(f"SELF-CHECK FAILED S{s}: {k} vs stored {g.loc[s, 'cross_kappa_csp']}")
        n = [int((pred == c).sum()) for c in lda.classes_]
        auc = roc_auc_score(yte == lda.classes_[1], lda.decision_function(F))
        rows.append(dict(subject=s, n_test=len(yte), pred_class1=n[0], pred_class2=n[1],
                         majority_share=max(n) / len(yte), cross_kappa_csp=k, auc=auc))
        print(f"S{s}: predicted {n[0]}/{n[1]}, kappa {k:.2f}, AUC {auc:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "confusion_check.csv", index=False)
    print("self-check PASS")


if __name__ == "__main__":
    main()
