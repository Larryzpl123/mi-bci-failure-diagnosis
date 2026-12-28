#!/usr/bin/env python3
"""
explore_overplot.py -- candidate fixes for the two overplotting problems, rendered
side by side so the choice is made by looking rather than by arguing.

    python explore_overplot.py --dataset lee2019_mi

FIGURE 2, n = 54. Wilke's Fundamentals of Data Visualization puts this dataset in the
"moderate" band: partial transparency and jittering are the recommended tools, and 2D
histograms / hexbins are explicitly for 100,000+ points. So hexbin is off the table --
it would be a technique borrowed from a problem we do not have. The real crowding is
17 subjects stacked on kappa = 0 within a narrow x band, which is a fact about the data,
not a drawing error, and the fix has to SHOW that pileup rather than hide it.

    v1  smaller markers + partial transparency
    v2  v1 + marginal rug ticks on both axes
    v3  v1 + marginal histograms

FIGURE 4, 54 permutation nulls. The 54-panel grid is 9.2 x 25.1 in and prints nowhere.
Two compact alternatives that carry the same claim (is the observed value outside its
own null?):

    fA  ridgeline of all 54 nulls, sorted, with the observed value marked
    fB  null-interval forest: one row per subject, the null's 2.5-97.5% span as a line,
        the observed delta as a dot, sorted by delta
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                   # noqa: E402
import plot_common as C                                               # noqa: E402


def load(spec, name):
    return pd.read_csv(Path(spec.out_dir) / name).set_index("subject").sort_index()


# ---------------------------------------------------------------- figure 2
def _scatter_base(ax, d, low, alpha, size):
    m = d.index.isin(low)
    ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=size, facecolor="none",
               edgecolor="black", linewidth=0.8, alpha=alpha, zorder=3)
    ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=size, marker="s",
               facecolor="0.25", edgecolor="black", linewidth=0.7, alpha=alpha, zorder=4)
    b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
    xs = np.linspace(d["sep_ratio"].min() - .02, d["sep_ratio"].max() + .02, 50)
    ax.plot(xs, b * xs + a, color="black", linewidth=0.9, linestyle="--", zorder=2)


def figure2_variants(spec, out_dir):
    d = load(spec, "phase2_separability.csv")
    p1 = load(spec, "phase1_results.csv")
    low = C.low_performers(spec, p1)
    r, p = pearsonr(d["sep_ratio"], d["kappa"])
    lo, hi = C.fisher_ci(r, len(d))
    stat = (f"r({len(d)-2}) = {r:.2f},  p < .0001\n95% CI [{lo:.2f}, {hi:.2f}]"
            .replace("0.", "."))
    xlim = C.padded_limits(d["sep_ratio"])
    ylim = C.padded_limits(d["kappa"])

    # v1 -- transparency + smaller markers
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    _scatter_base(ax, d, low, alpha=0.55, size=26)
    ax.set_xlim(*xlim); ax.set_ylim(ylim[0], ylim[1] * 1.28)
    ax.set_xlabel("Riemannian separability index (between / within)")
    ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)")
    ax.text(.04, .96, stat, transform=ax.transAxes, va="top", fontsize=9)
    plt.tight_layout()
    C.save(fig, "v1_alpha", out_dir); plt.close(fig)

    # v2 -- + marginal rug
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    _scatter_base(ax, d, low, alpha=0.55, size=26)
    ax.set_xlim(*xlim); ax.set_ylim(ylim[0], ylim[1] * 1.28)
    for v in d["sep_ratio"]:
        ax.plot([v, v], [ylim[0], ylim[0] + (ylim[1] - ylim[0]) * 0.022],
                color="black", linewidth=0.7, alpha=0.6, zorder=1)
    for v in d["kappa"]:
        ax.plot([xlim[0], xlim[0] + (xlim[1] - xlim[0]) * 0.018], [v, v],
                color="black", linewidth=0.7, alpha=0.6, zorder=1)
    ax.set_xlabel("Riemannian separability index (between / within)")
    ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)")
    ax.text(.05, .96, stat, transform=ax.transAxes, va="top", fontsize=9)
    plt.tight_layout()
    C.save(fig, "v2_rug", out_dir); plt.close(fig)

    # v3 -- + marginal histograms
    fig = plt.figure(figsize=(5.6, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                          hspace=0.04, wspace=0.04)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)
    _scatter_base(ax, d, low, alpha=0.55, size=26)
    ax.set_xlim(*xlim); ax.set_ylim(ylim[0], ylim[1] * 1.12)
    axt.hist(d["sep_ratio"], bins=18, facecolor="0.82", edgecolor="black", linewidth=0.4)
    axr.hist(d["kappa"], bins=18, orientation="horizontal", facecolor="0.82",
             edgecolor="black", linewidth=0.4)
    # NOT set_xticks([]): axt shares its x axis with ax, so clearing the ticks here
    # clears them on the scatter too and the figure loses its axis labels entirely.
    axt.tick_params(labelbottom=False, bottom=False, left=False, labelleft=False)
    axr.tick_params(labelleft=False, left=False, bottom=False, labelbottom=False)
    for a_ in (axt, axr):
        for s in a_.spines.values():
            s.set_visible(False)
    ax.set_xlabel("Riemannian separability index (between / within)")
    ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)")
    ax.text(.04, .96, stat, transform=ax.transAxes, va="top", fontsize=9)
    C.save(fig, "v3_marginal", out_dir); plt.close(fig)


# ---------------------------------------------------------------- figure 4
def figure4_variants(spec, out_dir):
    perm = load(spec, "phase3b_permutation.csv")
    subs = sorted(perm.index)
    nulls = {s: np.load(Path(spec.nulls_dir) / f"perm_null_delta_S{s}.npy") for s in subs}
    order = list(perm["delta"].sort_values().index)          # a ranking, which the
    n_perm = len(nulls[subs[0]])                             # ridgeline needs to work

    # fA -- ridgeline, sorted by observed delta
    fig, ax = plt.subplots(figsize=(4.6, 9.0))
    step, xs = 1.0, np.linspace(-1.0, 1.0, 400)
    from scipy.stats import gaussian_kde
    for i, s in enumerate(order):
        k = gaussian_kde(nulls[s])
        y = k(xs); y = y / y.max() * 0.9 * step
        base = i * step
        ax.fill_between(xs, base, base + y, facecolor="0.88", edgecolor="black",
                        linewidth=0.4, zorder=2 + i * 0.001)
        obs = perm.loc[s, "delta"]
        ax.plot([obs, obs], [base, base + 0.9 * step], color="black",
                linewidth=1.1, zorder=2 + i * 0.001 + 0.0005)
    ax.set_yticks([i * step for i in range(len(order))])
    ax.set_yticklabels([f"S{s}" for s in order], fontsize=6)
    ax.set_xlabel("Δκ under permuted labels")
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.6, len(order) * step + 0.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Permutation nulls, {n_perm} per subject\n(sorted by observed Δκ)",
                 fontsize=8.5)
    plt.tight_layout()
    C.save(fig, "fA_ridgeline", out_dir); plt.close(fig)

    # fB -- null-interval forest
    fig, ax = plt.subplots(figsize=(4.4, 8.4))
    ys = np.arange(len(order))
    for y, s in zip(ys, order):
        null = nulls[s]
        q_lo, q_hi = np.percentile(null, [2.5, 97.5])
        ax.plot([q_lo, q_hi], [y, y], color="0.55", linewidth=3.2,
                solid_capstyle="butt", zorder=2)
        obs, pv = perm.loc[s, "delta"], perm.loc[s, "p_delta"]
        sig = pv <= 1.0 / (n_perm + 1) + 1e-12 or obs < q_lo or obs > q_hi
        ax.scatter([obs], [y], s=22, marker="o" if not sig else "D",
                   facecolor="black" if sig else "white",
                   edgecolor="black", linewidth=0.9, zorder=3)
    ax.axvline(0, color="black", linewidth=0.7, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"S{s}" for s in order], fontsize=6)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlabel("Δκ  (FBCSP − CSP+LDA)")
    ax.set_title("Grey bar: central 95% of that subject's\npermutation null. "
                 "Dot: observed Δκ.", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    C.save(fig, "fB_forest", out_dir); plt.close(fig)

    outside = [s for s in order
               if not (np.percentile(nulls[s], 2.5) <= perm.loc[s, "delta"]
                       <= np.percentile(nulls[s], 97.5))]
    print(f"  subjects whose observed Δκ falls outside its own central 95% null: "
          f"{len(outside)} -> {outside}")

    # fB2 -- the forest, made to agree with the analysis instead of merely resembling it.
    #
    # fB above has a defect that would have shipped: its grey bar is the null's CENTRAL
    # 95%, which is two-sided, while p_delta in the CSV is ONE-SIDED (proportion of the
    # null at or above the observed value). They disagree on which subjects look
    # significant -- 11 dots fall outside a two-sided band, 6 subjects have p_delta <= .05,
    # and the two sets are not nested (S46 has p = .047 but sits inside the two-sided
    # band; six subjects sit below the band because FBCSP was WORSE, which a one-sided
    # test cannot flag). A reader counting dots would get a different number from the one
    # in the text.
    #
    # So: the bar stays two-sided and descriptive, and the FILL encodes the actual
    # reported test. Bar and dot then answer two different questions and say so.
    n_uncorr = int((perm["p_delta"] <= 0.05).sum())
    alpha_bonf = 0.05 / len(order)
    n_bonf = int((perm["p_delta"] <= alpha_bonf).sum())

    fig, ax = plt.subplots(figsize=(4.6, 8.6))
    for y, s in zip(np.arange(len(order)), order):
        null = nulls[s]
        ax.plot([null.min(), null.max()], [y, y], color="0.70", linewidth=0.8,
                solid_capstyle="butt", zorder=2)
        q_lo, q_hi = np.percentile(null, [2.5, 97.5])
        ax.plot([q_lo, q_hi], [y, y], color="0.55", linewidth=3.0,
                solid_capstyle="butt", zorder=3)
        obs, sig = perm.loc[s, "delta"], perm.loc[s, "p_delta"] <= 0.05
        ax.scatter([obs], [y], s=24, marker="D" if sig else "o",
                   facecolor="black" if sig else "white",
                   edgecolor="black", linewidth=0.9, zorder=4)
    ax.axvline(0, color="black", linewidth=0.7, zorder=1)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"S{s}" for s in order], fontsize=6)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlabel("Δκ  (FBCSP − CSP+LDA)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "Thin line: full permutation null (1000 values).\n"
        "Grey bar: central 95%. Filled ◆: p ≤ .05, one-sided, uncorrected.\n"
        f"{n_uncorr} of {len(order)} reach p ≤ .05; {n_bonf} survive "
        f"α = .05/{len(order)} = {alpha_bonf:.5f}".replace("0.0009", ".0009"),
        fontsize=7.5, pad=8)
    plt.tight_layout()
    C.save(fig, "fB2_forest_twotier", out_dir); plt.close(fig)
    print(f"  p_delta <= .05 (one-sided, uncorrected): {n_uncorr}")
    print(f"  p_delta <= .05/{len(order)} = {alpha_bonf:.6f}: {n_bonf}  "
          f"(floor of a 1000-permutation test is {1/1001:.6f}, so this is unreachable)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lee2019_mi")
    ap.add_argument("--out-dir", default="figures/_explore")
    args = ap.parse_args()
    spec = bci_datasets.get(args.dataset)
    C.apply()
    figure2_variants(spec, args.out_dir)
    figure4_variants(spec, args.out_dir)


if __name__ == "__main__":
    main()
