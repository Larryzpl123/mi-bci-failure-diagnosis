#!/usr/bin/env python3
"""
plot_dataset.py -- figures 2, 3 and 4 for any registered dataset.

    python plot_dataset.py --dataset bnci2014_001            # reproduces the archived set
    python plot_dataset.py --dataset bnci2015_001
    python plot_dataset.py --dataset bnci2015_001 --suggest-low   # choose the low set first
    python plot_dataset.py --dataset bnci2014_001 --auto-labels   # ignore the hand offsets

Figure 1 (the two-step schematic) is not here: it has no data in it, so it does not vary
by dataset and plot_figure1_framework.py stays as it is.

WHAT IS DERIVED NOW THAT WAS HARDCODED BEFORE
---------------------------------------------
    low performers      registry entry, and the script REFUSES if it is unset
    panel grid          from the subject count, 9 -> 3x3 as before, 12 -> 3x4
    axis limits         padded from the data instead of (0.20, 0.98) / (0.225, 0.755)
    label offsets       auto-placed, with the registry's hand-tuned dict taking priority
    r and p             recomputed from the CSVs at draw time, never transcribed
    the "p < .001" floor from the null length, not the literal 1000

2a's figures come out of this with the same low-performer set, the same 3x3 grid and the
same hand-tuned offsets, so the archived files are reproduced rather than replaced. The
axis limits are the one deliberate difference: the archived pair was hand-chosen and the
derived pair is slightly wider. Compare before overwriting anything that is submitted.
"""
import argparse
import signal
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bci_datasets                                                  # noqa: E402
import plot_common as C                                              # noqa: E402


def _load(spec, name, required=True):
    f = Path(spec.out_dir) / name
    if not f.exists():
        if required:
            raise SystemExit(f"FAIL: {f} not found. Run the matching phase first:\n"
                             f"  python run_phase.py --phase <n> --dataset {spec.key}")
        return None
    return pd.read_csv(f).set_index("subject").sort_index()


# ---------------------------------------------------------------------------
def figure2(spec, out_dir, auto_labels=False):
    """Separability index vs CSP+LDA kappa."""
    d = _load(spec, "phase2_separability.csv")
    p1 = _load(spec, "phase1_results.csv")
    low = C.low_performers(spec, p1)
    r, p = pearsonr(d["sep_ratio"], d["kappa"])
    lo, hi = C.fisher_ci(r, len(d))

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    m = d.index.isin(low)
    # Under the kappa <= 0 criterion two of the three datasets have NO subject at
    # chance. An empty set is a legitimate result of the stated rule, not a missing
    # value, so draw one unlabelled series rather than an empty second series with a
    # legend entry reading "Low performers ()".
    ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=42, facecolor="white",
               edgecolor="black", linewidth=1.0, zorder=3,
               label="Adequate performers" if len(low) else None)
    if len(low):
        # Naming 17 subjects in a legend is unreadable; name them only while the list
        # is short enough to be information rather than decoration.
        lab_low = ("Low performers (" + ", ".join(f"S{s}" for s in low) + ")"
                   if len(low) <= 6 else f"At chance, κ ≤ 0 (n = {len(low)})")
        ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=46, facecolor="0.25",
                   edgecolor="black", linewidth=1.0, marker="s", zorder=3, label=lab_low)

    b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
    xs = np.linspace(d["sep_ratio"].min() - .04, d["sep_ratio"].max() + .04, 50)
    ax.plot(xs, b * xs + a, color="black", linewidth=0.9, linestyle="--", zorder=2)

    ax.set_xlim(*C.padded_limits(d["sep_ratio"]))
    ylo, yhi = C.padded_limits(d["kappa"])
    ax.set_ylim(ylo, yhi)

    # The stats block sits at (.04, .95) in axes coordinates. On 2a nothing is up there;
    # on Lee2019 three subjects at kappa ~ .94 land on top of the CI line and the reader
    # sees "95% CI [.37, .3]". Raise the ceiling only when a point actually falls in the
    # band the text occupies, so datasets without a collision keep their derived limits
    # and the archived 2a figure is unchanged.
    TOP_BAND, TEXT_W = 0.18, 0.62
    xlo_, xhi_ = ax.get_xlim()
    xa = (d["sep_ratio"] - xlo_) / (xhi_ - xlo_)
    left = d["kappa"][(xa < TEXT_W) & ((d["kappa"] - ylo) / (yhi - ylo) > 1 - TOP_BAND)]
    if len(left):
        ax.set_ylim(ylo, max(yhi, ylo + (left.max() - ylo) / (1 - TOP_BAND)))

    # Per-point subject labels are informative at n = 9 and illegible at n = 54: 54
    # annotations in a 5.2 x 4.4 inch axes overlap no matter how they are placed, and a
    # figure that cannot be read is a worse failure than one without labels.
    LABEL_LIMIT = 20
    if len(d) <= LABEL_LIMIT:
        fixed = {}
        if spec.label_offsets and not auto_labels:
            pos = {s: i for i, s in enumerate(d.index)}
            fixed = {pos[s]: off for s, off in spec.label_offsets.items() if s in pos}
        offs = C.auto_offsets(d["sep_ratio"].to_numpy(), d["kappa"].to_numpy(), ax, fixed)
        for i, s in enumerate(d.index):
            ax.annotate(f"S{s}", (d.loc[s, "sep_ratio"], d.loc[s, "kappa"]),
                        textcoords="offset points", xytext=offs[i], fontsize=8)
    else:
        print(f"  note: {len(d)} subjects > {LABEL_LIMIT}, per-point labels suppressed "
              f"(they would overlap). Per-subject values are in the CSV.")

    ax.set_xlabel("Riemannian separability index (between / within)")
    ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)")
    # p is never zero. At n = 54 and r = .58 it is 4.6e-06, and "p = .0000" is a claim
    # no test can make. Same fix as plot_cross_dataset.py.
    pstr = "p < .0001" if p < 1e-4 else f"p = {p:.4f}".replace("0.", ".")
    txt = f"r({len(d)-2}) = {r:.2f},  {pstr}".replace("0.", ".")
    txt += f"\n95% CI [{lo:.2f}, {hi:.2f}]".replace("0.", ".")
    ax.text(.04, .95, txt, transform=ax.transAxes, va="top", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    C.save(fig, "figure2_separability", out_dir)
    print(f"  r={r:.4f} p={p:.5f} n={len(d)} CI=[{lo:.3f}, {hi:.3f}]")
    plt.close(fig)


# ---------------------------------------------------------------------------
def figure3(spec, out_dir, wrap=None):
    """
    Per-subject kappa for CSP+LDA, FBCSP and MDM.

    WRAPPING. One row of bars widens with the cohort: 0.62 in per subject is 6.8 in at
    n = 9 and 34.6 in at n = 54. Nothing prints 34.6 in wide, and squeezing 54 subjects
    into a 7.5 in column gives each bar about 1 mm. So above `wrap` subjects the axis is
    broken into stacked rows of at most `wrap` subjects, sharing one y scale and one
    legend. 9 and 12 subjects stay on a single row, so 2a's and BNCI2015-001's archived
    figures are unchanged.
    """
    d = _load(spec, "phase3_comparison.csv")
    p1 = _load(spec, "phase1_results.csv")
    low = set(C.low_performers(spec, p1))
    cols = [("kappa_csp", "CSP+LDA", "white"),
            ("kappa_fbcsp", "FBCSP", "0.55"),
            ("kappa_mdm", "MDM", "0.20")]
    cols = [c for c in cols if c[0] in d.columns]
    w = 0.26

    per_row = len(d) if not wrap else min(wrap, len(d))
    n_rows = int(np.ceil(len(d) / per_row))
    width = max(6.6, 0.62 * per_row + 1.2)
    vals = d[[c for c, _, _ in cols]].to_numpy()
    top, bot = float(vals.max()), float(vals.min())
    ylim = (min(0.0, bot * 1.15), top * 1.22)

    fig, axes = plt.subplots(n_rows, 1, figsize=(width, 3.7 * n_rows), squeeze=False)
    axes = axes.ravel()
    for r, ax in enumerate(axes):
        block = d.iloc[r * per_row:(r + 1) * per_row]
        x = np.arange(len(block))
        for i, (c, lab, fc) in enumerate(cols):
            ax.bar(x + (i - 1) * w, block[c], w, label=lab if r == 0 else None,
                   facecolor=fc, edgecolor="black", linewidth=0.8, zorder=3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{s}" for s in block.index])
        for lab, s_ in zip(ax.get_xticklabels(), block.index):
            if s_ in low:
                lab.set_fontweight("bold")
        # Every row keeps the full-cohort x span so the bars stay the same width in a
        # short final row instead of stretching to fill it.
        ax.set_xlim(-0.7, per_row - 0.3)
        ax.set_ylabel("Cohen's κ  (test session)")
        ax.set_ylim(*ylim)
    axes[0].legend(loc="upper right", ncol=len(cols), fontsize=8)
    plt.tight_layout()
    C.save(fig, "figure3_methods", out_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------
def figure4(spec, out_dir):
    """Permutation null of delta-kappa, one panel per subject."""
    perm = _load(spec, "phase3b_permutation.csv")
    subs = sorted(perm.index)
    rows, cols = C.grid_shape(len(subs))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 1.8 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, s in zip(axes, subs):
        f = Path(spec.nulls_dir) / f"perm_null_delta_S{s}.npy"
        if not f.exists():
            raise SystemExit(f"FAIL: {f} not found. The null for S{s} was never archived; "
                             f"re-run phase 3b for {spec.key}.")
        null = np.load(f)
        obs, pv = perm.loc[s, "delta"], perm.loc[s, "p_delta"]
        ax.hist(null, bins=28, facecolor="0.80", edgecolor="black",
                linewidth=0.4, zorder=2)
        ax.axvline(obs, color="black", linewidth=1.4, zorder=3)
        ax.set_title(f"S{s}   {C.fmt_p(pv, len(null))}", fontsize=8.5)
        ax.set_yticks([])
        ax.tick_params(labelsize=7.5)
        ax.spines["left"].set_visible(False)
    for ax in axes[len(subs):]:
        ax.set_visible(False)

    # x label on the bottom-most visible panel of each column
    for c in range(cols):
        col_axes = [axes[r * cols + c] for r in range(rows)
                    if r * cols + c < len(subs)]
        if col_axes:
            col_axes[-1].set_xlabel("Δκ under permuted labels", fontsize=8)
    n_perm = len(np.load(Path(spec.nulls_dir) / f"perm_null_delta_S{subs[0]}.npy"))
    fig.text(0.005, 0.5, f"Permutation count ({n_perm} per subject)", rotation=90,
             va="center", fontsize=8.5)
    plt.tight_layout(rect=[0.02, 0, 1, 1])
    C.save(fig, "figure4_nulls", out_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(bci_datasets.REGISTRY))
    ap.add_argument("--figures", default="2,3,4")
    ap.add_argument("--suggest-low", action="store_true",
                    help="print the low-performer candidate rules and exit")
    ap.add_argument("--auto-labels", action="store_true",
                    help="ignore the registry's hand-tuned label offsets")
    ap.add_argument("--wrap", type=int, default=18,
                    help="figure 3: max subjects per row (0 = one row, however wide)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    spec = bci_datasets.get(args.dataset)
    p1 = _load(spec, "phase1_results.csv")

    if args.suggest_low:
        C.suggest_low(p1, spec.n_classes, spec.key)
        return

    C.apply()
    out = args.out_dir or C.fig_dir(spec)
    print(f"dataset {spec.key} ({spec.label})")
    print(f"results {spec.out_dir}/   figures -> {out}/")
    print(f"low performers {spec.low_performers}   subjects {len(p1)}\n")

    want = {f.strip() for f in args.figures.split(",")}
    if "2" in want:
        figure2(spec, out, args.auto_labels)
    if "3" in want:
        figure3(spec, out, wrap=args.wrap or None)
    if "4" in want:
        figure4(spec, out)

    print("\nEvery number in these figures was read from the CSVs at draw time, so a "
          "figure cannot disagree with the analysis (hard rule 2).")
    print("LOOK AT THE OUTPUT before using it. The validator checks arithmetic, not "
          "whether two labels overlap.")


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
