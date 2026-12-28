"""
Merge step for phase 3p (deep baselines). Run from the repo root in bci-rev AFTER 3p has finished:
    python notes/merge_3p.py            (both protocols, every cohort that has output)

What it does, all fixed in docs/revision_notes.md R9 before 3p results existed (except where noted):
  1. Degenerate fits: >= 95% of test predictions in one class (rule written 2026-11-16 after BNCI S1-S3 only).
     A model is flagged UNRELIABLE under a protocol if, on any subject with plain-MDM kappa >= .50, all 5 seeds
     are degenerate. Its numbers are shown but no "not recoverable" verdict may rest on it.
  2. Rule 2 significance (chosen from the probe timing: one Lee fit 43.3 s > 10 s): test-label permutation,
     10,000 permutations, statistic = kappa averaged over the 5 seeds, the SAME permuted labels applied to all
     5 prediction vectors; p = (#null >= observed + 1) / (n + 1). Gate subjects only.
  3. Agreement check required by Rule 2: on plain MDM, the test-label p (computed here from freshly refitted MDM
     predictions) vs the training-label refit p already in phase3_comparison.csv (mdm_perm_p), at the cohort's
     Bonferroni level. Disagreements are listed; where they disagree both tests are reported.
Writes results/<cohort>/merge_3p_<protocol>.csv (one row per subject x model) and prints the tables.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

N_TESTLABEL = 10_000
DEGEN_SHARE = 0.95
RELIABLE_MDM_KAPPA = 0.50
COHORTS = ("bnci2015_001", "lee2019_mi", "bnci2014_001")
MODELS = ("ShallowFBCSPNet", "EEGNet")


def kappa_vec(y, P):
    """Cohen's kappa of each row of P (n_pred, n_trials) against y, vectorised. Same as sklearn's
    cohen_kappa_score for label sets that are equal (checked in the self-test below)."""
    classes = np.unique(np.concatenate([y, P.ravel()]))
    n = y.size
    po = (P == y[None, :]).mean(axis=1)
    pe = np.zeros(P.shape[0])
    for c in classes:
        pe += (P == c).mean(axis=1) * (y == c).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (po - pe) / (1 - pe)
    k[np.isclose(pe, 1.0)] = 0.0
    return k


def degenerate(pred):
    _, counts = np.unique(pred, return_counts=True)
    return counts.max() / pred.size >= DEGEN_SHARE


def testlabel_p(y, preds, n_perm=N_TESTLABEL, seed=0):
    """preds: (n_seeds, n_trials). Statistic: mean kappa over seeds. Labels permuted jointly for all seeds."""
    P = np.asarray(preds)
    obs = float(kappa_vec(y, P).mean())
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = kappa_vec(rng.permutation(y), P).mean()
    return obs, float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)), float(null.std())


def gate_set(out_dir, R):
    g = pd.read_csv(Path(out_dir) / "phase3g_within_session.csv")
    m = R._gate_mask(g)
    return sorted(int(s) for s in g.loc[m, "subject"])


def mdm_test_predictions(spec, ds, subj, R, P):
    from pyriemann.estimation import Covariances
    from pyriemann.classification import MDM
    d = R._prepare(spec, subj, ds)
    Xtr, ytr = P.epoch_band(d["raw_tr"], P.FMIN, P.FMAX)
    Xte, yte = P.epoch_band(d["raw_te"], P.FMIN, P.FMAX)
    cov = Covariances(estimator=P.COV_ESTIMATOR)
    return yte, MDM().fit(cov.transform(Xtr), ytr).predict(cov.transform(Xte))


def main():
    import run_phase as R
    import bci_datasets
    import bci_pipeline as P
    from sklearn.metrics import cohen_kappa_score

    # self-test of the vectorised kappa against sklearn
    rng = np.random.default_rng(1)
    for c in (2, 4):
        y = rng.integers(1, c + 1, 120); Pm = rng.integers(1, c + 1, (6, 120)); Pm[0] = y; Pm[1] = 1
        ref = [cohen_kappa_score(y, p) for p in Pm]
        if not np.allclose(kappa_vec(y, Pm), ref, atol=1e-12):
            raise SystemExit("kappa_vec disagrees with sklearn")
    print("self-test: vectorised kappa == sklearn (2 and 4 classes, incl. constant predictions)")

    for proto in ("A", "B"):
        print(f"\n################ protocol {proto} ################")
        for key in COHORTS:
            spec = bci_datasets.get(key)
            out = Path(spec.out_dir); nulls = Path(spec.nulls_dir)
            csv = out / f"phase3p_deep_baseline_{proto}.csv"
            if not csv.exists():
                print(f"\n{key}: no {csv.name} yet"); continue
            df = pd.read_csv(csv)
            ref = pd.read_csv(out / "phase3_comparison.csv").set_index("subject")
            gate = gate_set(out, R)
            alpha = P.bonferroni_alpha(len(gate)) if gate else np.nan
            subjects = sorted(df["subject"].unique())
            rows = []
            for s in subjects:
                f = nulls / f"preds_3p_{proto}_S{s}.npz"
                z = np.load(f)
                y = z["y_test"]
                for m in MODELS:
                    preds = np.stack([z[f"{m}_s{k}"] for k in range(5)])
                    deg = [degenerate(p) for p in preds]
                    ks = df[(df.subject == s) & (df.model == m)].sort_values("seed")["kappa"].to_numpy()
                    if not np.allclose(kappa_vec(y, preds), ks, atol=1e-9):
                        raise SystemExit(f"{key} S{s} {m}: stored kappa != kappa recomputed from predictions")
                    row = dict(subject=int(s), model=m, kappa_mean=float(ks.mean()), kappa_min=float(ks.min()),
                               kappa_max=float(ks.max()), n_degenerate=int(sum(deg)),
                               kappa_mdm=float(ref.loc[s, "kappa_mdm"]), kappa_fbcsp=float(ref.loc[s, "kappa_fbcsp"]),
                               gate=s in gate, p_testlabel=np.nan, testlabel_null_sd=np.nan)
                    if s in gate:
                        _, row["p_testlabel"], row["testlabel_null_sd"] = testlabel_p(y, preds, seed=P.SEED)
                    rows.append(row)
            res = pd.DataFrame(rows)
            res.to_csv(out / f"merge_3p_{proto}.csv", index=False)
            print(f"\n=== {key}, protocol {proto}: {len(subjects)} subjects ===")
            for m in MODELS:
                r = res[res.model == m]
                bad = r[(r.n_degenerate == 5) & (r.kappa_mdm >= RELIABLE_MDM_KAPPA)]
                flag = "UNRELIABLE" if len(bad) else "ok"
                print(f"  {m:16s} mean kappa {r.kappa_mean.mean():+.3f} (MDM {r.kappa_mdm.mean():+.3f}, FBCSP "
                      f"{r.kappa_fbcsp.mean():+.3f}); fits degenerate {int(r.n_degenerate.sum())}/{5 * len(r)}; "
                      f"subjects with all 5 degenerate {int((r.n_degenerate == 5).sum())}; reliability: {flag}"
                      + (f" (S{', S'.join(str(x) for x in bad.subject)})" if len(bad) else ""))
            if gate:
                print(f"  gate subjects {gate}, Bonferroni alpha {alpha:.5f} (subjects only)")
                for s in gate:
                    cells = []
                    for m in MODELS:
                        rr = res[(res.subject == s) & (res.model == m)].iloc[0]
                        cells.append(f"{m[:7]} {rr.kappa_mean:+.3f} p {rr.p_testlabel:.4f}"
                                     f"{'*' if rr.p_testlabel < alpha else ' '} deg {rr.n_degenerate}/5")
                    print(f"    S{s:<3d} " + " | ".join(cells))

            if proto == "A" and gate:      # agreement check, once per cohort
                ds = R._dataset(spec)
                print(f"  agreement check on plain MDM (refit training-label p from phase3_comparison vs test-label p):")
                n_dis = 0
                for s in gate:
                    y, pm = mdm_test_predictions(spec, ds, s, R, P)
                    k_obs = float(cohen_kappa_score(y, pm))
                    if abs(k_obs - float(ref.loc[s, "kappa_mdm"])) > 1e-9:
                        raise SystemExit(f"S{s}: refitted MDM kappa {k_obs} != phase3_comparison {ref.loc[s, 'kappa_mdm']}")
                    _, p_t, _ = testlabel_p(y, pm[None, :], seed=P.SEED)
                    p_r = float(ref.loc[s, "mdm_perm_p"]) if "mdm_perm_p" in ref.columns else np.nan
                    agree = (p_t < alpha) == (p_r < alpha) if not np.isnan(p_r) else None
                    n_dis += agree is False
                    print(f"    S{s:<3d} MDM kappa {k_obs:+.3f}  refit p {p_r:.4f}  test-label p {p_t:.4f}  "
                          f"{'agree' if agree else ('DISAGREE' if agree is False else 'refit p missing')}")
                print(f"  -> {n_dis} disagreement(s) among {len(gate)} gate subjects")


if __name__ == "__main__":
    main()
