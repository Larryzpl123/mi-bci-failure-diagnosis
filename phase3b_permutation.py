"""
Phase 3b: Paired permutation test on the FBCSP-vs-CSP gain.

For each subject, permute the TRAINING labels N_PERM times. On each permutation,
refit BOTH pipelines (CSP+LDA and FBCSP+LDA) on the SAME permuted labels and
predict the intact eval session. Record delta_kappa = kappa_FBCSP - kappa_CSP.

This builds the null distribution of the GAIN, which is what the
"methodological failure" claim requires -- not the null of either pipeline alone.

Design notes (these are the places the test could be silently wrong):
  - Filtering is precomputed once per subject: it is label-independent, so it is
    identical across permutations. Only CSP/selector/LDA refit inside the loop.
  - Training labels are permuted; test labels stay intact.
  - Both pipelines see the SAME permuted labels each iteration -> paired test.
  - SelectKBest and CSP are SUPERVISED, so both refit inside the loop. Fitting
    either outside would leak the real labels into the null.
  - p = (count + 1) / (N + 1). With N=1000 the floor is 1/1001 = .000999,
    which means "below this test's resolution" -> report p < .001, never p = .00099.
"""
import os
# Must be set BEFORE mne is imported. Joblib workers re-execute this module top
# level in fresh processes, so this line runs in every worker too.
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"

import sys
import platform
import numpy as np
import pandas as pd
import mne
import sklearn
import joblib
from joblib import Parallel, delayed
from tqdm import tqdm
from moabb.datasets import BNCI2014_001
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import cohen_kappa_score

# Silence MNE's per-fit rank/covariance chatter (126k CSP fits would emit ~2M lines)
mne.set_log_level("ERROR")

# --- Config: must match phase1/phase3 exactly ---
TMIN, TMAX = 0.5, 2.5
SUBJECTS = list(range(1, 10))
BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
N_CSP_FB = 4        # per band, FBCSP
N_CSP_SINGLE = 6    # single-band baseline (3 pairs)
K_BEST = 8
N_PERM = 1000
N_JOBS = -1
SEED = 0

# --- Provenance: print versions AS LOADED, not as assumed ---
print("=== environment (as loaded, not as assumed) ===", flush=True)
print(f"python     {sys.version.split()[0]}", flush=True)
print(f"platform   {platform.platform()}", flush=True)
print(f"machine    {platform.machine()}", flush=True)
print(f"numpy      {np.__version__}", flush=True)
print(f"mne        {mne.__version__}", flush=True)
print(f"sklearn    {sklearn.__version__}", flush=True)
print(f"pandas     {pd.__version__}", flush=True)
print(f"joblib     {joblib.__version__}", flush=True)
print(f"n_perm     {N_PERM}", flush=True)
print(f"seed       {SEED}", flush=True)
print(f"n_jobs     {N_JOBS}", flush=True)
print("=" * 46, flush=True)

dataset = BNCI2014_001()


def load_raw_session(raws_dict):
    raws = [raws_dict[k] for k in sorted(raws_dict.keys())]
    raw = mne.concatenate_raws([r.copy() for r in raws])
    raw.pick(picks="eeg")
    return raw


def epoch_band(raw, fmin, fmax):
    r = raw.copy().filter(fmin, fmax, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(r, verbose=False)
    ep = mne.Epochs(r, events, event_id=None, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True, verbose=False)
    return ep.get_data(copy=False), ep.events[:, -1]


def fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands):
    """Refit the full FBCSP pipeline on (possibly permuted) ytr. Returns predictions."""
    feats_tr, feats_te = [], []
    for bi in range(len(BANDS)):
        csp = CSP(n_components=N_CSP_FB, reg=None, log=True)
        csp.fit(Xtr_bands[bi], ytr)              # CSP is supervised -> inside loop
        feats_tr.append(csp.transform(Xtr_bands[bi]))
        feats_te.append(csp.transform(Xte_bands[bi]))
    Ftr = np.concatenate(feats_tr, axis=1)
    Fte = np.concatenate(feats_te, axis=1)
    sel = SelectKBest(mutual_info_classif, k=min(K_BEST, Ftr.shape[1]))
    Ftr_s = sel.fit_transform(Ftr, ytr)          # selector refit -> inside loop
    Fte_s = sel.transform(Fte)
    lda = LinearDiscriminantAnalysis().fit(Ftr_s, ytr)
    return lda.predict(Fte_s)


def fit_predict_csp(Xtr_single, ytr, Xte_single):
    """Refit the single-band CSP+LDA baseline on (possibly permuted) ytr."""
    csp = CSP(n_components=N_CSP_SINGLE, reg=None, log=True)
    csp.fit(Xtr_single, ytr)
    lda = LinearDiscriminantAnalysis().fit(csp.transform(Xtr_single), ytr)
    return lda.predict(csp.transform(Xte_single))


def one_permutation(perm_idx, Xtr_bands, ytr, Xte_bands, yte,
                    Xtr_single, Xte_single):
    """Permute training labels ONCE, run BOTH pipelines on that same permutation."""
    mne.set_log_level("ERROR")   # workers are fresh processes; parent setting is not inherited
    rng = np.random.default_rng(SEED + perm_idx)
    ytr_perm = rng.permutation(ytr)              # test labels stay intact
    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr_perm, Xte_bands)
    pred_csp = fit_predict_csp(Xtr_single, ytr_perm, Xte_single)
    k_fb = cohen_kappa_score(yte, pred_fb)
    k_csp = cohen_kappa_score(yte, pred_csp)
    return k_fb, k_csp, k_fb - k_csp


rows = []
for subj in SUBJECTS:
    print(f"\n=== Subject {subj} ===", flush=True)
    data = dataset.get_data(subjects=[subj])[subj]
    sess = sorted(data.keys())
    raw_tr = load_raw_session(data[sess[0]])
    raw_te = load_raw_session(data[sess[1]])

    # Precompute filtering ONCE (label-independent -> identical across permutations)
    Xtr_bands, Xte_bands = [], []
    ytr = yte = None
    for (lo, hi) in BANDS:
        Xtr_b, ytr_b = epoch_band(raw_tr, lo, hi)
        Xte_b, yte_b = epoch_band(raw_te, lo, hi)
        Xtr_bands.append(Xtr_b)
        Xte_bands.append(Xte_b)
        if ytr is None:
            ytr, yte = ytr_b, yte_b
    Xtr_single, _ = epoch_band(raw_tr, 8, 30)
    Xte_single, _ = epoch_band(raw_te, 8, 30)

    # --- Observed (real labels) ---
    pred_fb = fit_predict_fbcsp(Xtr_bands, ytr, Xte_bands)
    pred_csp = fit_predict_csp(Xtr_single, ytr, Xte_single)
    k_fb_obs = cohen_kappa_score(yte, pred_fb)
    k_csp_obs = cohen_kappa_score(yte, pred_csp)
    d_obs = k_fb_obs - k_csp_obs
    print(f"observed: FBCSP={k_fb_obs:.3f} CSP={k_csp_obs:.3f} delta={d_obs:.3f}",
          flush=True)

    # --- Null distribution ---
    out = Parallel(n_jobs=N_JOBS)(
        delayed(one_permutation)(i, Xtr_bands, ytr, Xte_bands, yte,
                                 Xtr_single, Xte_single)
        for i in tqdm(range(N_PERM), desc=f"S{subj} perms", ncols=80))
    k_fb_null = np.array([o[0] for o in out])
    k_csp_null = np.array([o[1] for o in out])
    d_null = np.array([o[2] for o in out])

    # p = (#null >= observed + 1) / (n + 1) -- the +1 makes it a valid p-value
    p_fb = (np.sum(k_fb_null >= k_fb_obs) + 1) / (N_PERM + 1)
    p_csp = (np.sum(k_csp_null >= k_csp_obs) + 1) / (N_PERM + 1)
    p_delta = (np.sum(d_null >= d_obs) + 1) / (N_PERM + 1)

    rows.append(dict(subject=subj,
                     kappa_fbcsp=k_fb_obs, kappa_csp=k_csp_obs, delta=d_obs,
                     p_fbcsp=p_fb, p_csp=p_csp, p_delta=p_delta,
                     null_delta_mean=d_null.mean(),
                     null_delta_p95=np.percentile(d_null, 95)))
    print(f"p_FBCSP={p_fb:.4f}  p_CSP={p_csp:.4f}  p_delta={p_delta:.4f}",
          flush=True)
    np.save(f"permutation_nulls/perm_null_delta_S{subj}.npy", d_null)   # keep the raw null

df = pd.DataFrame(rows)
df.to_csv("results/phase3b_permutation.csv", index=False)
print("\n", df.round(4).to_string(index=False))
print("\nSaved phase3b_permutation.csv and per-subject null distributions.")
