#!/usr/bin/env python3
"""
elsevier_figs.py -- Figures 2, 3 and 4 redrawn AT Elsevier's printed width.

WHY
---
Elsevier's artwork sizing page gives four standard widths (30 / 90 / 140 / 190 mm) and
requires finished printed lettering of 7 pt, 6 pt minimum for sub/superscripts. A figure
submitted at a non-standard width is scaled by the typesetter, and the scaling multiplies
the type size too. The three figures this script replaces were drawn for the JNE
submission at whatever size looked right on screen:

    figure                       drawn at    scaled to 190 mm   9 pt becomes
    figure5_cross_dataset.pdf     254 mm          x0.75            6.8 pt
    figure3_methods.png           165 mm          x1.15            ok, but 90 mm -> 4.9 pt
    figure4_nulls.pdf             175 mm          x1.09            similar

Drawing at final size removes the scaling step and the failure with it. Everything here
is set in two sizes only, 8 pt and 7 pt, so nothing can silently fall under the limit.

    figure 2 -> 190 mm (double column), 4 panels
    figure 3 -> 140 mm (1.5 column), 9 subjects x 3 decoders
    figure 4 -> 140 mm (1.5 column), 3 x 3 null distributions

WHY NOT plot_common.save()
--------------------------
C.save() passes bbox_inches="tight", which CROPS the canvas to the ink and therefore
changes the width after the fact -- a figure carefully built at 140 mm comes out at 132.
That silently defeats the entire point of drawing at final size, and elsevier_sized.py has
the same bug. save_exact() below writes the canvas as laid out, and main() then reads each
PDF's MediaBox back and fails if the width is not what was asked for. A size claim that is
never measured is a size claim that is eventually wrong.

    python elsevier_figs.py                       # all three, into figures/elsevier/
    python elsevier_figs.py --only 3
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                   # noqa: E402
import plot_common as C                                               # noqa: E402
import plot_cross_dataset as X                                        # noqa: E402

MM = 1 / 25.4
W_SINGLE, W_ONE_HALF, W_DOUBLE = 90.0, 140.0, 190.0
PT_BODY, PT_SMALL, PT_PANEL = 8.0, 7.0, 9.0
REF_2A = "bnci2014_001"


def style():
    C.apply()
    plt.rcParams.update({
        "font.size": PT_BODY,
        "axes.labelsize": PT_BODY, "axes.titlesize": PT_BODY,
        "xtick.labelsize": PT_SMALL, "ytick.labelsize": PT_SMALL,
        "legend.fontsize": PT_SMALL,
        # TrueType, not Type 3: what Elsevier's artwork check wants in a vector figure.
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_exact(fig, stem, out_dir, w_mm):
    """Write the canvas as laid out. No bbox_inches -- see the module docstring."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/{stem}.{ext}", dpi=600, facecolor="white")
    got = pdf_width_mm(Path(out_dir) / f"{stem}.pdf")
    if abs(got - w_mm) > 0.5:
        sys.exit(f"FAIL: {stem}.pdf is {got:.1f} mm wide, asked for {w_mm:.0f} mm. "
                 f"Something cropped or padded the canvas.")
    print(f"  wrote {out_dir}/{stem}.pdf / .png -- {got:.1f} mm wide, "
          f"smallest type {PT_SMALL:.0f} pt printed")


def pdf_width_mm(path):
    m = re.search(rb"/MediaBox\s*\[([^\]]*)\]", Path(path).read_bytes())
    v = [float(x) for x in m.group(1).split()]
    return (v[2] - v[0]) / 72 * 25.4


# R9 / BPEX: leading zeros are kept, as in the text (the JNM version stripped them).
def nz(s):
    return s


# cohort names as the manuscript writes them
NAMES = {"bnci2014_001": "BCI IV 2a", "bnci2015_001": "BNCI2015-001", "lee2019_mi": "Lee2019"}


# --------------------------------------------------------------------------
# Figure 2 -- three scatters + forest, 190 mm
# --------------------------------------------------------------------------
def figure2(out_dir):
    # collect() and pooled() are imported from plot_cross_dataset rather than
    # reimplemented, so the numbers in this figure cannot drift from the ones that
    # script prints and the manuscript quotes.
    entries = X.collect(list(bci_datasets.REGISTRY))
    pool = X.pooled(entries)
    n_ds = len(entries)

    # Two separate rectangles rather than one 2-row gridspec: panel D's row labels are
    # dataset names and need a ~45 mm left margin, while the scatter row needs ~15 mm.
    # Sharing one gridspec left margin either clips the forest labels (what happened on
    # the first render, hidden previously by bbox_inches="tight" silently expanding the
    # canvas) or wastes a third of the scatter row.
    H = 122.0
    fig = plt.figure(figsize=(W_DOUBLE * MM, H * MM))
    gs = fig.add_gridspec(1, n_ds, left=0.078, right=0.995, top=0.910, bottom=0.535,
                          wspace=0.09)

    ally = np.concatenate([e["d"]["kappa"].to_numpy() for e in entries])
    ylo, yhi = C.padded_limits(ally)
    axes = []
    for i, e in enumerate(entries):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        d, spec = e["d"], e["spec"]
        m = d.index.isin(set(spec.low_performers or ()))
        mk, fc = X.MARKERS[i % len(X.MARKERS)], X.FACES[i % len(X.FACES)]
        ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=16, marker=mk,
                   facecolor=fc, edgecolor="black", linewidth=0.6, zorder=3)
        if m.any():
            ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=18, marker=mk,
                       facecolor="0.25", edgecolor="black", linewidth=0.7, zorder=4)
        b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
        xs = np.linspace(d["sep_ratio"].min(), d["sep_ratio"].max(), 50)
        ax.plot(xs, b * xs + a, color="black", linewidth=0.7, linestyle="--", zorder=2)

        ax.set_xlim(*C.padded_limits(d["sep_ratio"].to_numpy()))
        ax.set_ylim(ylo, yhi + (yhi - ylo) * 0.26)
        pstr = "p < 0.0001" if e["p"] < 1e-4 else nz(f"p = {e['p']:.4f}")
        txt = nz(f"r({e['n'] - 2}) = {e['r']:.2f}, {pstr}")
        txt += nz(f"\n95% CI [{e['lo']:.2f}, {e['hi']:.2f}]")
        if m.any():
            txt += f"\nfilled: {int(m.sum())} at chance (κ ≤ 0)"
        ax.text(.035, .97, txt, transform=ax.transAxes, va="top", fontsize=PT_SMALL)
        lab = NAMES.get(e["key"], spec.label)
        ax.set_title(f"{lab}\n{spec.n_classes}-class, {spec.n_channels} ch, n = {e['n']}",
                     fontsize=PT_SMALL, pad=4)
        ax.set_xlabel("classDis", fontsize=PT_BODY)
        ax.text(-0.20 if i == 0 else -0.07, 1.16, "ABCDE"[i], transform=ax.transAxes,
                fontsize=PT_PANEL, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Cohen's κ  (CSP-LDA, test session)", fontsize=PT_BODY)
        else:
            ax.tick_params(labelleft=False)

    axB = fig.add_axes([0.298, 0.105, 0.697, 0.315])
    rows = [(f"{NAMES.get(e['key'], e['spec'].label)}   n = {e['n']}", e["r"], e["lo"], e["hi"], False)
            for e in entries]
    if pool:
        rows.append((f"Pooled (Fisher z)   n = {pool['n']}",
                     pool["r"], pool["lo"], pool["hi"], True))
    ys = np.arange(len(rows))[::-1]
    VALX = 1.42
    for y, (lab, r, lo, hi, is_pool) in zip(ys, rows):
        axB.plot([lo, hi], [y, y], color="black",
                 linewidth=1.4 if is_pool else 1.0, solid_capstyle="butt", zorder=2)
        for e_ in (lo, hi):
            axB.plot([e_, e_], [y - 0.10, y + 0.10], color="black",
                     linewidth=1.0, zorder=2)
        axB.scatter([r], [y], s=38 if is_pool else 26,
                    marker="D" if is_pool else "o",
                    facecolor="black" if is_pool else "white",
                    edgecolor="black", linewidth=0.8, zorder=3)
        axB.text(VALX, y, nz(f"{r:.2f} [{lo:.2f}, {hi:.2f}]"),
                 ha="right", va="center", fontsize=PT_SMALL,
                 fontweight="bold" if is_pool else "normal")

    axB.axvline(0.53, color="0.45", linewidth=0.7, linestyle=":", zorder=1)
    axB.text(0.51, ys.max() + 0.50, "Blankertz et al. (2010)  r = 0.53",
             ha="right", va="bottom", fontsize=PT_SMALL, color="0.25")
    axB.set_yticks(ys)
    axB.set_yticklabels([r[0] for r in rows], fontsize=PT_SMALL)
    axB.set_xlim(0.0, 1.45)
    axB.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_ylim(-0.6, ys.max() + 1.00)
    axB.set_xlabel("Pearson r (classDis vs κ), 95% CI", fontsize=PT_BODY)
    axB.spines["left"].set_visible(False)
    axB.spines["bottom"].set_bounds(0.0, 1.0)
    axB.tick_params(axis="y", length=0)
    axB.text(-0.405, 1.05, "ABCDE"[n_ds], transform=axB.transAxes,
             fontsize=PT_PANEL, fontweight="bold")

    save_exact(fig, "figure2_cross_dataset_190mm", out_dir, W_DOUBLE)
    plt.close(fig)
    for e in entries:
        print(f"    {e['key']:<16} r = {e['r']:.4f}  n = {e['n']}  "
              f"CI [{e['lo']:.3f}, {e['hi']:.3f}]  2dp [{e['lo']:.2f}, {e['hi']:.2f}]")
    if pool:
        print(f"    {'POOLED':<16} r = {pool['r']:.4f}  n = {pool['n']}  "
              f"CI [{pool['lo']:.3f}, {pool['hi']:.3f}]")


# --------------------------------------------------------------------------
# Figure 3 -- 2a kappa by decoder, 140 mm
# --------------------------------------------------------------------------
def figure3(out_dir):
    spec = bci_datasets.get(REF_2A)
    d = pd.read_csv(Path(spec.out_dir) / "phase3_comparison.csv") \
          .set_index("subject").sort_index()
    p1 = pd.read_csv(Path(spec.out_dir) / "phase1_results.csv").set_index("subject")
    # The caption says "the three lowest baseline performers"; that set is DERIVED from
    # phase 1 here rather than hardcoded as {2,5,6}, so if phase 1 is ever re-run and the
    # ordering changes, the bold labels and the caption move together.
    low = set(p1["kappa"].nsmallest(3).index)
    if low != {2, 5, 6}:
        print(f"    NOTE: the three lowest 2a baseline performers are now {sorted(low)}, "
              f"not [2, 5, 6]. The Figure 3 caption names them -- update it.")

    cols = [("kappa_csp", "CSP-LDA", "white"),
            ("kappa_fbcsp", "FBCSP", "0.55"),
            ("kappa_mdm", "MDM", "0.20")]
    x = np.arange(len(d))
    w = 0.26

    fig = plt.figure(figsize=(W_ONE_HALF * MM, 75.0 * MM))
    ax = fig.add_axes([0.095, 0.115, 0.895, 0.865])
    for i, (c, lab, fc) in enumerate(cols):
        ax.bar(x + (i - 1) * w, d[c], w, label=lab, facecolor=fc,
               edgecolor="black", linewidth=0.6, zorder=3)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{s}" for s in d.index], fontsize=PT_SMALL)
    for lab_, s_ in zip(ax.get_xticklabels(), d.index):
        if s_ in low:
            lab_.set_fontweight("bold")
    ax.set_ylabel("Cohen's κ  (session E)", fontsize=PT_BODY)
    ax.set_ylim(0, max(d[[c for c, _, _ in cols]].max()) * 1.24)
    ax.legend(loc="upper right", ncol=3, fontsize=PT_SMALL, borderpad=0.4,
              handlelength=1.4, columnspacing=1.2)
    save_exact(fig, "figure3_methods_140mm", out_dir, W_ONE_HALF)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 4 -- 2a null distributions, 140 mm
# --------------------------------------------------------------------------
def figure4(out_dir):
    spec = bci_datasets.get(REF_2A)
    perm = pd.read_csv(Path(spec.out_dir) / "phase3b_permutation.csv").set_index("subject")
    subs = sorted(perm.index)
    nulls = {}
    for s in subs:
        f = Path(spec.nulls_dir) / f"perm_null_delta_S{s}.npy"
        if not f.exists():
            sys.exit(f"FAIL: {f} is missing. Figure 4 draws the stored nulls; it does "
                     f"not re-run the permutation, and it will not draw a partial grid.")
        nulls[s] = np.load(f)

    fig, axes = plt.subplots(3, 3, figsize=(W_ONE_HALF * MM, 105.0 * MM), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.965, bottom=0.105,
                        hspace=0.42, wspace=0.13)
    outside = []
    for ax, s in zip(axes.ravel(), subs):
        null, obs = nulls[s], perm.loc[s, "delta"]
        pv = perm.loc[s, "p_delta"]
        ax.hist(null, bins=28, facecolor="0.80", edgecolor="black", linewidth=0.3,
                zorder=2)
        ax.axvline(obs, color="black", linewidth=1.1, zorder=3)
        if obs > null.max():
            outside.append(s)
        ptxt = "p < 0.001" if pv <= 1 / (len(null) + 1) else nz(f"p = {pv:.3f}")
        ax.set_title(f"S{s}   {ptxt}", fontsize=PT_SMALL, pad=3)
        ax.set_yticks([])
        ax.tick_params(labelsize=PT_SMALL)
        ax.spines["left"].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Δκ under permuted labels", fontsize=PT_BODY)
    fig.text(0.012, 0.53, "Permutation count (1000 per subject)", rotation=90,
             va="center", fontsize=PT_BODY)

    # The caption claims S5 is the ONLY subject whose observed gain lies completely
    # outside its null. That is a claim about the data, so it is checked here.
    if outside != [5]:
        sys.exit(f"FAIL: the subjects whose observed Δκ exceeds every null value are "
                 f"{outside}, but the Figure 4 caption says S5 is the only one. "
                 f"Fix the caption or the data before shipping this figure.")
    save_exact(fig, "figure4_nulls_140mm", out_dir, W_ONE_HALF)
    plt.close(fig)
    print(f"    checked: observed Δκ exceeds every null value for {outside} only")


def figure_s1(out_dir):
    """Supplementary Figure S1: the 54 Lee2019 delta-kappa nulls, drawn as two separate
    page-sized figures (S1-S28, S29-S54). It used to be one tall image cut in two, which
    left a row of panel titles on the wrong page and split the axis label."""
    spec = bci_datasets.get("lee2019_mi")
    perm = pd.read_csv(Path(spec.out_dir) / "phase3b_permutation.csv").set_index("subject")
    subs = sorted(perm.index)
    nulls = {s: np.load(Path(spec.nulls_dir) / f"perm_null_delta_S{s}.npy") for s in subs}
    lo = min(min(v.min() for v in nulls.values()), perm["delta"].min()) - 0.05
    hi = max(max(v.max() for v in nulls.values()), perm["delta"].max()) + 0.05
    for part, group in enumerate((subs[:28], subs[28:]), 1):
        fig, axes = plt.subplots(7, 4, figsize=(165 * MM, 200 * MM))
        fig.subplots_adjust(left=0.06, right=0.985, top=0.975, bottom=0.06,
                            hspace=0.55, wspace=0.12)
        for i, ax in enumerate(axes.ravel()):
            if i >= len(group):
                ax.set_visible(False)
                continue
            s = group[i]
            pv = perm.loc[s, "p_delta"]
            ax.hist(nulls[s], bins=28, facecolor="0.80", edgecolor="black", linewidth=0.3)
            ax.axvline(perm.loc[s, "delta"], color="black", linewidth=1.1)
            ptxt = "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"
            ax.set_title(f"S{s}   {ptxt}", fontsize=PT_SMALL, pad=3)
            ax.set_xlim(lo, hi)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if i + 4 >= len(group):
                ax.set_xlabel("Δκ under permuted labels", fontsize=PT_SMALL)
            else:
                ax.tick_params(labelbottom=False)
        fig.text(0.015, 0.52, "Permutation count (1000 per subject)", rotation=90,
                 va="center", fontsize=PT_BODY)
        save_exact(fig, f"figureS1_part{part}", out_dir, 165)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/elsevier")
    ap.add_argument("--only", nargs="*", type=int, choices=[1, 2, 3, 4], help="1 = Supplementary Figure S1")
    args = ap.parse_args()
    style()
    want = args.only or [1, 2, 3, 4]
    for n in want:
        print(f"figure {n}:")
        {1: figure_s1, 2: figure2, 3: figure3, 4: figure4}[n](args.out_dir)


if __name__ == "__main__":
    main()
