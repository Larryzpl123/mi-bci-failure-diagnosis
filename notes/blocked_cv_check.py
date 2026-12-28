"""
Blocked-CV robustness check for the Step-2 gate (phase 3g) and Step-4 test-session check (phase 3q).
Read-only on every existing result; writes results/<key>/robust_blocked_cv.csv. Does not modify run_phase.py.

WHY. Wong et al. 2026 (Nat Commun 10.1038/s41467-026-79123-2, sec. 7): with temporally autocorrelated trials,
randomised k-fold CV can overstate generalisation to independent trials. Phases 3g and 3q use
StratifiedKFold(5, shuffle=True, random_state=0). Both overstatements would push the same way (more subjects through
the gate, more "transfer failure" labels kept), so the gate subjects are re-scored with CHRONOLOGICAL BLOCKED folds:
KFold(5, shuffle=False) on trials in recording order. Identical pipelines otherwise (CSP(6)+LDA, MDM, OAS covariances).

RULE FIXED IN ADVANCE (2026-12-20, before any blocked number was seen; not publicly registered):
  * gate subject whose blocked within-TRAIN-session CSP kappa <= .20 (rounded to 9 dp): "gate membership not robust
    to blocked CV". The published classification stands; reported as a robustness result.
  * Step-4 subject (flagged, unrecovered) whose blocked within-TEST-session CSP kappa falls on the other side of .20
    from the stratified value: "Step-4 label not robust to blocked CV". Same treatment.
SELF-CHECK: the stratified arm must reproduce phase3g cv_kappa_csp/cv_kappa_mdm and phase3q cvte_kappa_csp/
cvte_kappa_mdm to 1e-9 for every subject, or the script stops.
ORDER CHECK: epochs must be in strictly increasing sample order, one per event, labels matching, else it stops.

Run on the Mac, repo root, bci-rev env (downloads only the gate subjects):
    python notes/blocked_cv_check.py --dataset bnci2015_001 --subjects 11
    python notes/blocked_cv_check.py --dataset lee2019_mi --subjects 5,12,13,15,17,20,22,30,35,50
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


def chrono_epochs(raw):
    X, y = P.epoch_band(raw, P.FMIN, P.FMAX)
    events, _ = P.raw_events(raw.copy().filter(P.FMIN, P.FMAX, fir_design="firwin", verbose=False))
    if len(events) != len(y):
        raise SystemExit(f"ORDER CHECK FAILED: {len(events)} events vs {len(y)} epochs (epochs dropped?)")
    if not np.all(np.diff(events[:, 0]) > 0):
        raise SystemExit("ORDER CHECK FAILED: events are not in strictly increasing sample order")
    if not np.array_equal(events[:, -1], y):
        raise SystemExit("ORDER CHECK FAILED: event codes do not match epoch labels")
    return X, y


def score(X, y, cv, n_jobs):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import cohen_kappa_score, make_scorer
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from mne.decoding import CSP
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    ks = make_scorer(cohen_kappa_score)
    Cov = Covariances(estimator=P.COV_ESTIMATOR).transform(X)
    pipe = Pipeline([("csp", CSP(n_components=P.N_CSP_SINGLE, reg=None, log=True)),
                     ("lda", LinearDiscriminantAnalysis())])
    c = cross_val_score(pipe, X, y, scoring=ks, cv=cv, n_jobs=n_jobs)
    m = cross_val_score(MDM(), Cov, y, scoring=ks, cv=cv, n_jobs=n_jobs)
    return c.mean(), c.std(), m.mean(), m.std()


def blocked_folds(y, k=5):
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=k, shuffle=False).split(np.zeros(len(y))))
    for i, (tr, te) in enumerate(folds):
        if set(np.unique(y[te])) != set(np.unique(y)) or set(np.unique(y[tr])) != set(np.unique(y)):
            raise SystemExit(f"blocked fold {i} is missing a class; blocked CV undefined for this subject")
    return folds


def main():
    from sklearn.model_selection import StratifiedKFold
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    P.preflight()
    spec = bci_datasets.get(a.dataset)
    out_dir = Path(spec.out_dir)
    g = pd.read_csv(out_dir / "phase3g_within_session.csv").set_index("subject")
    q = pd.read_csv(out_dir / "phase3q_within_test_session.csv").set_index("subject")
    gate = set(g.index[R._gate_mask(g)])
    subs = [int(s) for s in a.subjects.split(",")]
    if not set(subs) <= gate:
        raise SystemExit(f"not all requested subjects are gate subjects: {sorted(set(subs) - gate)}")
    ds = R._dataset(spec)
    strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for s in subs:
        d = R._prepare(spec, s, ds)
        row = dict(subject=s)
        for sess, raw, ref, cols in (("train", d["raw_tr"], g, ("cv_kappa_csp", "cv_kappa_mdm")),
                                     ("test", d["raw_te"], q, ("cvte_kappa_csp", "cvte_kappa_mdm"))):
            X, y = chrono_epochs(raw)
            sc, _, sm, _ = score(X, y, strat, a.n_jobs)
            for col, got in zip(cols, (sc, sm)):
                if abs(got - float(ref.loc[s, col])) >= 1e-9:
                    raise SystemExit(f"SELF-CHECK FAILED S{s} {col}: {got:.10f} vs stored {ref.loc[s, col]:.10f}")
            bc, bcsd, bm, bmsd = score(X, y, blocked_folds(y), a.n_jobs)
            row.update({f"{sess}_strat_csp": sc, f"{sess}_strat_mdm": sm,
                        f"{sess}_blocked_csp": bc, f"{sess}_blocked_csp_sd": bcsd,
                        f"{sess}_blocked_mdm": bm, f"{sess}_blocked_mdm_sd": bmsd})
        print(f"S{s}: train within CSP strat {row['train_strat_csp']:.3f} -> blocked {row['train_blocked_csp']:.3f} | "
              f"test within CSP strat {row['test_strat_csp']:.3f} -> blocked {row['test_blocked_csp']:.3f}", flush=True)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("subject")
    path = out_dir / "robust_blocked_cv.csv"
    if path.exists():
        old = pd.read_csv(path).set_index("subject")
        out = pd.concat([old.drop(index=[s for s in out.index if s in old.index]), out]).sort_index()
    out.to_csv(path)
    print(f"\nself-check PASS (stratified arm == stored 3g/3q to 1e-9). wrote {path}\n")
    print("PRE-REGISTERED READ-OUT")
    for s in subs:
        r = out.loc[s]
        gate_ok = round(r.train_blocked_csp, 9) > 0.20
        print(f"  S{s}: gate {'robust' if gate_ok else 'NOT robust to blocked CV'} "
              f"(train within {r.train_strat_csp:.3f} -> {r.train_blocked_csp:.3f}); "
              f"Step-4 side {'same' if (round(r.test_strat_csp,9) > .2) == (round(r.test_blocked_csp,9) > .2) else 'FLIPS'} "
              f"(test within {r.test_strat_csp:.3f} -> {r.test_blocked_csp:.3f})")
    print("  Step-4 'FLIPS' matters only for flagged subjects Step 3 did not recover (Figure 1).")


if __name__ == "__main__":
    main()
