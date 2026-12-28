"""
R9 final merge tables (docs/R9_code_plan.md section 5). Read-only on every phase output; pandas only (no mne / torch,
so it runs in any env). Run from the repo root:   python3 notes/merge_R9_tables.py
Writes:
  results/R9_table1_metric_consistency.csv  
  results/R9_table2_transfer_failures.csv   
  docs/R9_merge_tables.md                    (both tables, human-readable)
Conventions, all as already fixed elsewhere:
  * Step-1 kappa = phase2_separability.kappa (CSP+LDA cross-session); classDis = sep_ratio.
  * 3n metrics: mean over the 5 seeds (as merge_interim_3m_3n_3o.py).
  * Pooled r: fixed-effect Fisher z, weights n-3, 95% CI (the paper's Step-1 statistic). Self-check: classDis pooled
    must reproduce the paper's r = .66 [.50, .77].
  * Gate: cv_kappa_csp > .20 and cross_kappa_csp < .10, both rounded to 9 decimals (run_phase._gate_mask, 2026-11-30
    S10 fix). Cross-checked against the gate column merge_3p_A.csv got from run_phase itself.
  * Significance mark '*': p < Bonferroni .05 / (number of gate subjects in that cohort), subjects only; decoder-family
    correction NOT applied (reported separately in prose). BNCI: 1 gate subject -> .05. Lee: 10 -> .005.
  * 3q verdict: cvte_kappa_csp (rounded) > .20 -> transfer failure stands, else "session 2 not decodable".
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd

COH = {"bnci2014_001": Path("results"), "bnci2015_001": Path("results/bnci2015_001"),
       "lee2019_mi": Path("results/lee2019_mi")}
LAB = {"bnci2014_001": "2a", "bnci2015_001": "BNCI2015-001", "lee2019_mi": "Lee2019"}
GATE_WITHIN, GATE_CROSS, GATE_ROUND = 0.20, 0.10, 9
Z = 1.959964


def fisher_ci(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return math.tanh(z - Z * se), math.tanh(z + Z * se)


def fe_pool(pairs):
    pairs = [(r, n) for r, n in pairs if not np.isnan(r)]
    W = sum(n - 3 for _, n in pairs)
    zb = sum(math.atanh(r) * (n - 3) for r, n in pairs) / W
    se = 1 / math.sqrt(W)
    return math.tanh(zb), math.tanh(zb - Z * se), math.tanh(zb + Z * se), sum(n for _, n in pairs)


def spear(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


# ---------------- table 1 ----------------
METRICS = [("classDis", None), ("InterTaskDiff", "3n"), ("InterTrialVar", "3n"),
           ("btw_trial_spatial", "3o"), ("btw_trial_temporal", "3o"), ("btw_trial_frequency", "3o")]
t1 = []
for key, d in COH.items():
    s1 = pd.read_csv(d / "phase2_separability.csv").set_index("subject")
    n3 = pd.read_csv(d / "phase3n_ivanov_metrics.csv")
    assert (n3.groupby("subject").size() == 5).all(), f"{key}: 3n seeds incomplete"
    n3 = n3.groupby("subject")[["inter_task_diff", "inter_trial_var"]].mean()
    o3 = pd.read_csv(d / "phase3o_kojima_metrics.csv").set_index("subject")
    df = s1[["sep_ratio", "kappa"]].join(n3).join(o3[["btw_trial_spatial", "btw_trial_temporal", "btw_trial_frequency"]])
    assert len(df) == len(s1)
    df = df.rename(columns={"sep_ratio": "classDis", "inter_task_diff": "InterTaskDiff", "inter_trial_var": "InterTrialVar"})
    for m, src in METRICS:
        v = df[list(dict.fromkeys([m, "kappa", "classDis"]))].dropna()
        if len(v) < len(df):          # 3o temporal is undefined on 2a and BNCI (all NaN): report as not computable
            t1.append(dict(cohort=LAB[key], metric=m, source=src or "Step 1", n=len(v), r_kappa=np.nan, ci_lo=np.nan,
                           ci_hi=np.nan, rho_kappa=np.nan, rho_classDis=np.nan,
                           note="not computed on this cohort: 3o is spatial-only on 2a and BNCI (R9 note 2026-11-16)" if v.empty else f"undefined for {len(df) - len(v)} of {len(df)} subjects"))
            continue
        r = float(v[m].corr(v["kappa"])); lo, hi = fisher_ci(r, len(v))
        t1.append(dict(cohort=LAB[key], metric=m, source=src or "Step 1", n=len(v), r_kappa=r, ci_lo=lo, ci_hi=hi,
                       rho_kappa=spear(v[m], v["kappa"]),
                       rho_classDis=np.nan if m == "classDis" else spear(v[m], v["classDis"]), note=""))
t1 = pd.DataFrame(t1)
for m, src in METRICS:
    sub = t1[(t1.metric == m) & t1.r_kappa.notna()]
    r, lo, hi, n = fe_pool(zip(sub.r_kappa, sub.n))
    rho_k = fe_pool(zip(sub.rho_kappa, sub.n))[0]
    rho_c = np.nan if m == "classDis" else fe_pool(zip(sub.rho_classDis, sub.n))[0]
    t1 = pd.concat([t1, pd.DataFrame([dict(cohort=f"pooled FE ({len(sub)} cohorts)", metric=m, source=src or "Step 1",
                    n=n, r_kappa=r, ci_lo=lo, ci_hi=hi, rho_kappa=rho_k, rho_classDis=rho_c,
                    note="rho pooled by the same Fisher-z weighting (approximate)")])], ignore_index=True)
pc = t1[(t1.metric == "classDis") & t1.cohort.str.startswith("pooled")].iloc[0]
assert round(pc.r_kappa, 2) == 0.66 and round(pc.ci_lo, 2) == 0.50 and round(pc.ci_hi, 2) == 0.77 and pc.n == 75, \
    f"self-check FAILED: pooled classDis r {pc.r_kappa:.3f} [{pc.ci_lo:.3f}, {pc.ci_hi:.3f}] n {pc.n} != paper .66 [.50, .77]"
t1.to_csv("results/R9_table1_metric_consistency.csv", index=False)

# ---------------- table 2 ----------------
rows = []
for key in ("bnci2015_001", "lee2019_mi", "bnci2014_001"):
    d = COH[key]
    g = pd.read_csv(d / "phase3g_within_session.csv").set_index("subject")
    gate = g[(g.cv_kappa_csp.round(GATE_ROUND) > GATE_WITHIN) & (g.cross_kappa_csp.round(GATE_ROUND) < GATE_CROSS)].index.tolist()
    m3pA = pd.read_csv(d / "merge_3p_A.csv")
    assert sorted(m3pA[m3pA.gate].subject.unique().tolist()) == sorted(gate), f"{key}: gate differs from merge_3p_A"
    if not gate:
        continue
    alpha = 0.05 / len(gate)
    cmp_ = pd.read_csv(d / "phase3_comparison.csv").set_index("subject")
    b3 = pd.read_csv(d / "phase3b_permutation.csv").set_index("subject")
    h3 = pd.read_csv(d / "phase3h_mdm_permutation.csv").set_index("subject")
    i3 = pd.read_csv(d / "phase3i_recentered_mdm.csv").set_index("subject")
    j3 = pd.read_csv(d / "phase3j_decoders.csv").set_index("subject")
    q3 = pd.read_csv(d / "phase3q_within_test_session.csv").set_index("subject")
    m3 = pd.read_csv(d / "phase3m_perm_gate.csv")
    p3 = {pr: pd.read_csv(d / f"merge_3p_{pr}.csv") for pr in ("A", "B")}
    eeg_unrel = {}
    for pr, df in p3.items():
        e = df[df.model == "EEGNet"]
        eeg_unrel[pr] = bool(((e.n_degenerate == 5) & (e.kappa_mdm >= 0.50)).any())
    for s in gate:
        cvte = float(q3.loc[s, "cvte_kappa_csp"])
        r = dict(cohort=LAB[key], subject=int(s), alpha=alpha,
                 within_cv_csp=g.loc[s, "cv_kappa_csp"], cross_csp=cmp_.loc[s, "kappa_csp"], p_csp=b3.loc[s, "p_csp"],
                 cvte_csp=cvte, cvte_csp_sd=q3.loc[s, "cvte_kappa_csp_sd"],
                 verdict_3q="transfer failure" if round(cvte, GATE_ROUND) > GATE_WITHIN else "session 2 not decodable",
                 cross_fbcsp=cmp_.loc[s, "kappa_fbcsp"], p_fbcsp=b3.loc[s, "p_fbcsp"],
                 cross_mdm=cmp_.loc[s, "kappa_mdm"], p_mdm=h3.loc[s, "p_mdm"],
                 rc_mdm_3i=i3.loc[s, "kappa_mdm_rc"], p_rc_mdm_3i=i3.loc[s, "p_mdm_rc"],
                 rcmdm_3j=j3.loc[s, "kappa_rcmdm"], p_rcmdm_3j=j3.loc[s, "p_rcmdm"],
                 rpa_3j=j3.loc[s, "kappa_rpa"], p_rpa_3j=j3.loc[s, "p_rpa"],
                 naive_3j=j3.loc[s, "kappa_naive"], p_naive_3j=j3.loc[s, "p_naive"])
        for meth, tag in (("B_rc_cal", "3m_B"), ("C_rc_pool", "3m_C"), ("D_target_only", "3m_D")):
            x = m3[(m3.subject == s) & (m3.method == meth) & (m3.k == 30)]
            assert len(x) == 1, f"{key} S{s} {meth}: 3m row missing"
            r[f"{tag}_k30"] = float(x.observed_kappa.iloc[0]); r[f"p_{tag}_k30"] = float(x.p_value.iloc[0])
        for pr, df in p3.items():
            for mdl, tag in (("ShallowFBCSPNet", "shallow"), ("EEGNet", "eegnet")):
                x = df[(df.subject == s) & (df.model == mdl)].iloc[0]
                r[f"{tag}_{pr}"] = x.kappa_mean; r[f"p_{tag}_{pr}"] = x.p_testlabel
            r[f"eegnet_unreliable_{pr}"] = eeg_unrel[pr]
        rows.append(r)
t2 = pd.DataFrame(rows)
assert len(t2) == 11, f"expected 11 gate subjects, got {len(t2)}"
t2.to_csv("results/R9_table2_transfer_failures.csv", index=False)

# ---------------- markdown ----------------
def f(x, d=2):
    return "" if pd.isna(x) else f"{x:+.{d}f}"


def kp(r, k, p):
    if pd.isna(r[k]):
        return ""
    star = "*" if (not pd.isna(r[p]) and r[p] < r["alpha"]) else ""
    pp = "" if pd.isna(r[p]) else (f" (<.001){star}" if r[p] < 0.001 else f" ({r[p]:.3f}){star}")
    return f"{r[k]:+.2f}{pp}"


L = ["# R9 merge tables (generated by notes/merge_R9_tables.py; do not hand-edit)", "",
     "## Table 1. Metric consistency", "",
     "Pearson r with Step-1 cross-session CSP kappa, 95% Fisher CI; Spearman rho with kappa and with classDis. "
     "Pooled = fixed-effect Fisher z, weights n-3. classDis pooled reproduces the paper's .66 [.50, .77] (asserted).", "",
     "| metric | cohort | n | r with kappa [95% CI] | rho with kappa | rho with classDis | note |",
     "|---|---|---|---|---|---|---|"]
for m, _ in METRICS:
    for _, r in t1[t1.metric == m].iterrows():
        ci = "" if pd.isna(r.r_kappa) else f"{r.r_kappa:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
        L.append(f"| {m} | {r.cohort} | {r.n} | {ci} | {f(r.rho_kappa)} | {f(r.rho_classDis)} | {r.note} |")
L += ["", "## Table 2. Gate (transfer-failure) subjects, 11 after the S10 fix", "",
      "kappa (p). `*` = p below Bonferroni .05 / gate subjects in that cohort (BNCI .05, Lee .005), subjects only. "
      "3m at k = 30. 3p = mean over 5 seeds, test-label permutation 10,000. "
      "EEGNet is flagged UNRELIABLE on BNCI (protocols A and B) by the pre-registered rule; read its BNCI column with that flag.", "",
      "### 2a. Gate, 3q, classical decoders", "",
      "| cohort | S | within CV | cross CSP | 3q cvte (sd) | 3q verdict | FBCSP | MDM |", "|---|---|---|---|---|---|---|---|"]
for _, r in t2.iterrows():
    L.append(f"| {r.cohort} | {r.subject} | {f(r.within_cv_csp)} | {kp(r, 'cross_csp', 'p_csp')} | "
             f"{f(r.cvte_csp)} ({r.cvte_csp_sd:.2f}) | {r.verdict_3q} | {kp(r, 'cross_fbcsp', 'p_fbcsp')} | {kp(r, 'cross_mdm', 'p_mdm')} |")
L += ["", "### 2b. Alignment and calibration (3i, 3j, 3m)", "",
      "| cohort | S | 3i rcMDM | 3j rcMDM | 3j RPA | 3j naive | 3m B k30 | 3m C k30 | 3m D k30 |", "|---|---|---|---|---|---|---|---|---|"]
for _, r in t2.iterrows():
    L.append(f"| {r.cohort} | {r.subject} | {kp(r, 'rc_mdm_3i', 'p_rc_mdm_3i')} | {kp(r, 'rcmdm_3j', 'p_rcmdm_3j')} | "
             f"{kp(r, 'rpa_3j', 'p_rpa_3j')} | {kp(r, 'naive_3j', 'p_naive_3j')} | {kp(r, '3m_B_k30', 'p_3m_B_k30')} | "
             f"{kp(r, '3m_C_k30', 'p_3m_C_k30')} | {kp(r, '3m_D_k30', 'p_3m_D_k30')} |")
L += ["", "### 2c. Deep baselines (3p)", "",
      "| cohort | S | Shallow A | EEGNet A | Shallow B | EEGNet B |", "|---|---|---|---|---|---|"]
for _, r in t2.iterrows():
    L.append(f"| {r.cohort} | {r.subject} | {kp(r, 'shallow_A', 'p_shallow_A')} | {kp(r, 'eegnet_A', 'p_eegnet_A')}"
             f"{' (unrel.)' if r.eegnet_unreliable_A else ''} | {kp(r, 'shallow_B', 'p_shallow_B')} | "
             f"{kp(r, 'eegnet_B', 'p_eegnet_B')}{' (unrel.)' if r.eegnet_unreliable_B else ''} |")
Path("docs").mkdir(exist_ok=True)
Path("docs/R9_merge_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print("\nself-checks passed: pooled classDis = paper .66 [.50, .77]; gate == run_phase gate (merge_3p_A); 11 gate subjects")
