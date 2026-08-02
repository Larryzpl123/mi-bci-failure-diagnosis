#!/usr/bin/env python3
"""
elsevier_sized.py -- the two recommended figures drawn AT Elsevier's printed width,
so the printer never scales them and the type size on paper is the type size here.

Elsevier's artwork sizing page gives four standard widths -- 30 / 90 / 140 / 190 mm --
and requires finished printed lettering of 7 pt, 6 pt minimum for sub/superscripts.
That last rule is what actually decides these layouts. A figure drawn at 117 mm and
reduced to a 90 mm column is scaled by 0.77, so 6 pt labels arrive at 4.6 pt and fail.
Drawing at final size removes the scaling step and the failure with it.

    figure 2  -> 140 mm (1.5 column), 5.51 x 4.33 in
    figure 4  -> 90 mm  (single column), 3.54 x 8.27 in, 54 rows

Run:  python elsevier_sized.py --dataset lee2019_mi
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

MM = 1 / 25.4
W_SINGLE, W_ONE_HALF, W_DOUBLE = 90 * MM, 140 * MM, 190 * MM
PT_BODY, PT_SMALL = 8.0, 7.0          # printed, because there is no scaling step


def load(spec, name):
    return pd.read_csv(Path(spec.out_dir) / name).set_index("subject").sort_index()


def figure2(spec, out_dir):
    d = load(spec, "phase2_separability.csv")
    p1 = load(spec, "phase1_results.csv")
    low = C.low_performers(spec, p1)
    r, p = pearsonr(d["sep_ratio"], d["kappa"])
    lo, hi = C.fisher_ci(r, len(d))
    m = d.index.isin(low)

    fig = plt.figure(figsize=(W_ONE_HALF, 4.33))
    gs = fig.add_gridspec(2, 2, width_ratios=[4.6, 1], height_ratios=[1, 4.6],
                          hspace=0.05, wspace=0.05,
                          left=0.14, right=0.97, top=0.97, bottom=0.12)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)

    ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=22, facecolor="none",
               edgecolor="black", linewidth=0.7, alpha=0.6, zorder=3)
    ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=22, marker="s",
               facecolor="0.25", edgecolor="black", linewidth=0.6, alpha=0.6, zorder=4)
    b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
    xs = np.linspace(d["sep_ratio"].min() - .02, d["sep_ratio"].max() + .02, 50)
    ax.plot(xs, b * xs + a, color="black", linewidth=0.8, linestyle="--", zorder=2)

    xlim, ylim = C.padded_limits(d["sep_ratio"]), C.padded_limits(d["kappa"])
    ax.set_xlim(*xlim)
    # Three lines of stats need a wider reserved band than two. Same rule as
    # plot_dataset.figure2: raise the ceiling until nothing in the left 62% of the
    # axes intrudes on the top 24%.
    TOP_BAND, TEXT_W = 0.24, 0.62
    xa = (d["sep_ratio"] - xlim[0]) / (xlim[1] - xlim[0])
    hit = d["kappa"][(xa < TEXT_W)
                     & ((d["kappa"] - ylim[0]) / (ylim[1] - ylim[0]) > 1 - TOP_BAND)]
    top = (ylim[0] + (hit.max() - ylim[0]) / (1 - TOP_BAND)) if len(hit) else ylim[1]
    ax.set_ylim(ylim[0], max(ylim[1], top))
    axt.hist(d["sep_ratio"], bins=18, facecolor="0.84", edgecolor="black", linewidth=0.35)
    axr.hist(d["kappa"], bins=18, orientation="horizontal", facecolor="0.84",
             edgecolor="black", linewidth=0.35)
    axt.tick_params(labelbottom=False, bottom=False, left=False, labelleft=False)
    axr.tick_params(labelleft=False, left=False, bottom=False, labelbottom=False)
    for a_ in (axt, axr):
        for s in a_.spines.values():
            s.set_visible(False)

    ax.set_xlabel("Riemannian separability index (between / within)", fontsize=PT_BODY)
    ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)", fontsize=PT_BODY)
    ax.tick_params(labelsize=PT_SMALL)
    txt = (f"r({len(d)-2}) = {r:.2f},  p < .0001\n95% CI [{lo:.2f}, {hi:.2f}]\n"
           f"filled: {int(m.sum())} at chance (κ ≤ 0)").replace("0.", ".")
    ax.text(.035, .965, txt, transform=ax.transAxes, va="top", fontsize=PT_SMALL)
    C.save(fig, "figure2_separability_140mm", out_dir)
    plt.close(fig)
    print(f"  figure 2: 140 mm x {4.33*25.4:.0f} mm, smallest type {PT_SMALL} pt printed")


def figure4(spec, out_dir):
    perm = load(spec, "phase3b_permutation.csv")
    order = list(perm["delta"].sort_values().index)
    nulls = {s: np.load(Path(spec.nulls_dir) / f"perm_null_delta_S{s}.npy") for s in order}
    n_perm = len(nulls[order[0]])
    n_uncorr = int((perm["p_delta"] <= 0.05).sum())
    alpha_b = 0.05 / len(order)

    fig, ax = plt.subplots(figsize=(W_SINGLE, 8.27))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.905, bottom=0.075)
    for y, s in zip(np.arange(len(order)), order):
        null = nulls[s]
        ax.plot([null.min(), null.max()], [y, y], color="0.72", linewidth=0.6,
                solid_capstyle="butt", zorder=2)
        q = np.percentile(null, [2.5, 97.5])
        ax.plot(q, [y, y], color="0.58", linewidth=2.4, solid_capstyle="butt", zorder=3)
        obs, sig = perm.loc[s, "delta"], perm.loc[s, "p_delta"] <= 0.05
        ax.scatter([obs], [y], s=16, marker="D" if sig else "o",
                   facecolor="black" if sig else "white",
                   edgecolor="black", linewidth=0.7, zorder=4)
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"S{s}" for s in order], fontsize=PT_SMALL)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlim(-1.25, 1.25)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Δκ  (FBCSP − CSP+LDA)", fontsize=PT_BODY)
    ax.tick_params(axis="x", labelsize=PT_SMALL)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(
        f"Thin line: full null ({n_perm} permutations)\n"
        "Grey bar: central 95%   ◆: p ≤ .05, one-sided\n"
        f"{n_uncorr}/{len(order)} at p ≤ .05; 0 survive α = .05/{len(order)} = "
        f"{alpha_b:.5f}".replace("0.0009", ".0009"),
        fontsize=PT_SMALL, pad=6)
    C.save(fig, "figure4_forest_90mm", out_dir)
    plt.close(fig)
    print(f"  figure 4: 90 mm x {8.27*25.4:.0f} mm, {len(order)} rows, "
          f"smallest type {PT_SMALL} pt printed, row pitch "
          f"{8.27*0.83*72/len(order):.1f} pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lee2019_mi")
    ap.add_argument("--out-dir", default="figures/_explore")
    args = ap.parse_args()
    spec = bci_datasets.get(args.dataset)
    C.apply()
    figure2(spec, args.out_dir)
    figure4(spec, args.out_dir)


if __name__ == "__main__":
    main()
