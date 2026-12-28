#!/usr/bin/env python3
"""
plot_cross_dataset.py -- the figure the multi-dataset argument actually needs.

    python plot_cross_dataset.py
    python plot_cross_dataset.py --datasets bnci2014_001 bnci2015_001

WHAT IT SHOWS AND WHY
---------------------
Panels A-C: the separability index against decoding kappa, ONE PANEL PER DATASET,
sharing a y axis. This answers "does the index predict decoding in a cohort that is
not the nine subjects of 2a?"

Panel D: the correlation itself, as a point with its 95% Fisher interval, one row per
dataset plus the pooled estimate. This answers the question the JNE desk rejection made
unavoidable: r = .89 on n = 9 has a 95% interval of [.55, .98], whose lower bound is
essentially Blankertz et al. (2010)'s r = .53. Panel D is where a reader sees the interval
shrink as n grows, and it is the honest version of the headline. Drawing r without its
interval is what invited the criticism in the first place.

WHY SMALL MULTIPLES RATHER THAN ONE SCATTER
-------------------------------------------
The first real-data render put all three cohorts on one pair of axes, and it did not
work. The index is a ratio of geodesic distances and its scale depends on the channel
count: Lee2019's 62 channels inflate the within-class term, so all 54 of its subjects
landed between x = 0.15 and 0.4 while 2a and BNCI2015-001 spread out to 1.2. The largest
cohort -- the one carrying the replication -- was a vertical smear in which no
relationship was visible. Nothing was wrong with the data; the shared axis was wrong.

One panel per dataset keeps every cohort on its own x scale, which is also the honest
statement: these are three separate correlations, not one. It removes any temptation to
draw a pooled regression line, which would have been a scale artifact dressed as a
finding. The pooled row in panel D is a meta-analytic combination of the z-transformed
correlations, which IS legitimate, and is labelled as such.

Panel D prints its numbers in a right-hand value column rather than above each point.
The centred labels used to sit on top of the Blankertz reference line at r = .53.

STYLE
-----
Grayscale, because JNE required it and Elsevier does not forbid it. Colour is free online
at Elsevier and costs money in print; before switching, VERIFY Journal of Neuroscience
Methods' current figure policy rather than assuming, and do not carry Paper 3's colour
convention across.
"""
import argparse
import math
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

MARKERS = ["o", "s", "^", "D", "v"]
# Adequate performers get LIGHT fills so that a dark fill means exactly one
# thing across every dataset: low performer. Shape carries dataset identity.
FACES = ["white", "0.78", "0.90", "0.66", "0.84"]


def collect(keys):
    out = []
    for k in keys:
        spec = bci_datasets.get(k)
        f = Path(spec.out_dir) / "phase2_separability.csv"
        if not f.exists():
            print(f"  skip {k}: {f} not found")
            continue
        d = pd.read_csv(f).set_index("subject").sort_index()
        r, p = pearsonr(d["sep_ratio"], d["kappa"])
        lo, hi = C.fisher_ci(r, len(d))
        out.append(dict(key=k, spec=spec, d=d, r=r, p=p, n=len(d), lo=lo, hi=hi))
    if not out:
        raise SystemExit("FAIL: no phase2_separability.csv anywhere. Nothing to plot.")
    return out


def pooled(entries):
    """
    Fixed-effect meta-analytic combination of Fisher z, weighted by n - 3.
    This is legitimate where pooling the raw points is not: z is on a common scale
    whatever the class count, and the weights are exactly the inverse variances.
    """
    zs = [math.atanh(e["r"]) for e in entries]
    ws = [e["n"] - 3 for e in entries]
    if any(w <= 0 for w in ws):
        return None
    z = sum(w * v for w, v in zip(ws, zs)) / sum(ws)
    se = 1.0 / math.sqrt(sum(ws))
    from scipy.stats import norm
    c = norm.ppf(0.975)
    return dict(r=math.tanh(z), lo=math.tanh(z - c * se), hi=math.tanh(z + c * se),
                n=sum(e["n"] for e in entries))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--stem", default="figure5_cross_dataset")
    args = ap.parse_args()

    keys = args.datasets or list(bci_datasets.REGISTRY)
    entries = collect(keys)
    C.apply()

    n_ds = len(entries)
    fig = plt.figure(figsize=(3.15 * n_ds, 6.5))
    gs = fig.add_gridspec(2, n_ds, height_ratios=[1.0, 0.92], hspace=0.42, wspace=0.10)

    # ---- panels A..C : one scatter per dataset, shared y --------------------
    ally = np.concatenate([e["d"]["kappa"].to_numpy() for e in entries])
    ylo, yhi = C.padded_limits(ally)
    axes = []
    for i, e in enumerate(entries):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        d, spec = e["d"], e["spec"]
        low = set(spec.low_performers or ())
        m = d.index.isin(low)
        mk, fc = MARKERS[i % len(MARKERS)], FACES[i % len(FACES)]
        ax.scatter(d.loc[~m, "sep_ratio"], d.loc[~m, "kappa"], s=34, marker=mk,
                   facecolor=fc, edgecolor="black", linewidth=0.9, zorder=3)
        if m.any():
            ax.scatter(d.loc[m, "sep_ratio"], d.loc[m, "kappa"], s=40, marker=mk,
                       facecolor="0.25", edgecolor="black", linewidth=1.1, zorder=4)
        b, a = np.polyfit(d["sep_ratio"], d["kappa"], 1)
        xs = np.linspace(d["sep_ratio"].min(), d["sep_ratio"].max(), 50)
        ax.plot(xs, b * xs + a, color="black", linewidth=0.9, linestyle="--", zorder=2)

        ax.set_xlim(*C.padded_limits(d["sep_ratio"].to_numpy()))
        ax.set_ylim(ylo, yhi + (yhi - ylo) * 0.22)   # headroom for the in-panel stats
        pstr = "p < .0001" if e["p"] < 1e-4 else f"p = {e['p']:.4f}".replace("0.", ".")
        txt = f"r({e['n']-2}) = {e['r']:.2f}, {pstr}".replace("0.", ".")
        txt += f"\n95% CI [{e['lo']:.2f}, {e['hi']:.2f}]".replace("0.", ".")
        if m.any():
            txt += f"\nfilled: {int(m.sum())} at chance (κ ≤ 0)"
        ax.text(.04, .97, txt, transform=ax.transAxes, va="top", fontsize=7)
        lab = spec.label if len(spec.label) < 34 else spec.key
        ax.set_title(f"{lab}\n{spec.n_classes}-class, {spec.n_channels} ch, n = {e['n']}",
                     fontsize=8, pad=6)
        ax.set_xlabel("Separability index", fontsize=8.5)
        ax.text(-0.14 if i == 0 else -0.06, 1.10, "ABCDE"[i], transform=ax.transAxes,
                fontsize=11, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Cohen's κ  (CSP+LDA, test session)")
        else:
            ax.tick_params(labelleft=False)

    # The "each cohort has its own x scale" explanation used to be drawn here, as a
    # single line stretched across all three panels. It landed on top of every x tick
    # label. It is caption text, not figure text; CAPTION_NOTE below is printed to
    # stdout so it travels with the figure instead of being lost.

    # ---- panel D : forest ---------------------------------------------------
    axB = fig.add_subplot(gs[1, :])
    rows = [(f"{e['spec'].label}   n = {e['n']}", e["r"], e["lo"], e["hi"], False)
            for e in entries]
    pool = pooled(entries) if len(entries) > 1 else None
    if pool:
        rows.append((f"Pooled (Fisher z)   n = {pool['n']}",
                     pool["r"], pool["lo"], pool["hi"], True))

    ys = np.arange(len(rows))[::-1]
    VALX = 1.42                      # right-hand value column
    for y, (lab, r, lo, hi, is_pool) in zip(ys, rows):
        axB.plot([lo, hi], [y, y], color="black",
                 linewidth=1.8 if is_pool else 1.2, solid_capstyle="butt", zorder=2)
        for e_ in (lo, hi):
            axB.plot([e_, e_], [y - 0.09, y + 0.09], color="black", linewidth=1.2, zorder=2)
        axB.scatter([r], [y], s=70 if is_pool else 52,
                    marker="D" if is_pool else "o",
                    facecolor="black" if is_pool else "white",
                    edgecolor="black", linewidth=1.1, zorder=3)
        # Values live in their own column. Centring them over the point put them on
        # top of the r = .53 reference line.
        axB.text(VALX, y, f"{r:.2f} [{lo:.2f}, {hi:.2f}]".replace("0.", "."),
                 ha="right", va="center", fontsize=8,
                 fontweight="bold" if is_pool else "normal")

    axB.axvline(0.53, color="0.45", linewidth=0.9, linestyle=":", zorder=1)
    # Right-aligned just left of the line: centring it put the reference line through
    # the middle of the text.
    axB.text(0.51, ys.max() + 0.52, "Blankertz et al. (2010)  r = .53",
             ha="right", va="bottom", fontsize=7.5, color="0.25")
    axB.set_yticks(ys)
    axB.set_yticklabels([r[0] for r in rows], fontsize=8)
    axB.set_xlim(0.0, 1.45)
    axB.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_ylim(-0.6, ys.max() + 1.05)
    axB.set_xlabel("Pearson r (separability index vs κ), 95% CI")
    axB.spines["left"].set_visible(False)
    axB.spines["bottom"].set_bounds(0.0, 1.0)
    axB.tick_params(axis="y", length=0)
    axB.text(-0.075, 1.02, "ABCDE"[n_ds], transform=axB.transAxes,
             fontsize=11, fontweight="bold")

    C.save(fig, args.stem, args.out_dir)
    plt.close(fig)

    print("\nCAPTION NOTE (paste into the figure legend):")
    print("  Each cohort has its own x scale: the separability index is a ratio of")
    print("  geodesic distances and its magnitude depends on the channel count, so the")
    print("  three panels are not on a common axis and no pooled regression line is")
    print("  drawn. Filled markers are subjects at or below chance (kappa <= 0).")
    print()
    for e in entries:
        print(f"  {e['key']:<16} r = {e['r']:.4f}  p = {e['p']:.5f}  n = {e['n']}  "
              f"95% CI [{e['lo']:.3f}, {e['hi']:.3f}]  width {e['hi']-e['lo']:.3f}")
    if pool:
        print(f"  {'POOLED':<16} r = {pool['r']:.4f}                n = {pool['n']}  "
              f"95% CI [{pool['lo']:.3f}, {pool['hi']:.3f}]  "
              f"width {pool['hi']-pool['lo']:.3f}")
        print("\n  The pooled row is a fixed-effect combination of Fisher z weighted by")
        print("  n - 3. Report it as such, and say in Methods that the raw points are")
        print("  NOT pooled because the index's scale depends on the class count.")


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
