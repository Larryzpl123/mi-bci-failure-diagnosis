"""
plot_phase3b.py — Figure 4: the paired-permutation null distributions.

WHAT THIS DOES AND DOES NOT DO
------------------------------
This is a PLOT-ONLY script. It reads the already-computed null distributions
(perm_null_delta_S{1..9}.npy) and the observed deltas (phase3b_permutation.csv)
and draws them. It recomputes NOTHING. Running it cannot change a single result.
"compute once, plot many" -- exactly like plot_phase1/2/3.py.

WHICH ANALYSIS THIS SHOWS -- be precise in the caption
------------------------------------------------------
This is variant A (left-mastoid reference, no EOG correction) = phase3b. It is
the main analysis, and the one that matches Ang et al. (2012)'s preprocessing.
The figure's honest one-line claim is the one that survives every variant:

    S5 is the only subject whose observed gain falls OUTSIDE its own null
    distribution -- zero of 1000 permutations reach it.

Do NOT let the caption say "the only significant gain". Under variant C (EOG
correction) S6 also crosses the Bonferroni line. What is variant-invariant, and
what this figure shows for variant A, is that S5's observed sits beyond the
entire null while everyone else's sits inside theirs.

STYLE
-----
Matches the project's existing APA figures (phase1/2/3): grayscale, no gridlines,
no top/right spines, boxed legend, NO in-figure title (captions live in the
document), black sans-serif. Saves PDF (vector) + TIF (300 dpi) + PNG (preview),
same save_pub() as the other plot scripts.

Usage:
    conda activate bci
    python plot_phase3b.py

Outputs:
    phase3b_null_distributions.pdf / .tif / .png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Publication style: identical to phase1/2/3 plot scripts ---
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "font.family": "sans-serif",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def save_pub(basename):
    plt.savefig(f"figures/{basename}.pdf")
    plt.savefig(f"figures/{basename}.tif", dpi=300)
    plt.savefig(f"figures/{basename}.png", dpi=300)


FAILING = {2, 5, 6}     # the three low performers; emphasised like the other figs
N_PERM = 1000


def load():
    df = pd.read_csv("results/phase3b_permutation.csv").set_index("subject")
    nulls = {s: np.load(f"permutation_nulls/perm_null_delta_S{s}.npy") for s in range(1, 10)}
    # sanity: the .npy and the csv must describe the same run
    for s in range(1, 10):
        assert len(nulls[s]) == N_PERM, f"S{s}: {len(nulls[s])} perms, expected {N_PERM}"
    return df, nulls


def figure(df, nulls):
    """3x3 small multiples: each subject's Δκ null, observed marked.
    One panel per subject makes the dissociation visible AND kills the
    cherry-picking objection -- all nine are shown, none selected."""
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.5), sharex=True)

    # shared x-range so panels are comparable at a glance
    lo = min(nulls[s].min() for s in range(1, 10))
    hi = max(max(nulls[s].max(), df.loc[s, "delta"]) for s in range(1, 10))
    pad = (hi - lo) * 0.06
    xlim = (lo - pad, hi + pad)
    bins = np.linspace(*xlim, 34)

    for ax, s in zip(axes.flat, range(1, 10)):
        d_null = nulls[s]
        obs = df.loc[s, "delta"]
        p = df.loc[s, "p_delta"]

        is_fail = s in FAILING
        ax.hist(d_null, bins=bins,
                color="#B0B0B0" if not is_fail else "#707070",
                edgecolor="white", linewidth=0.3, zorder=2)

        # observed gain: solid black line
        ax.axvline(obs, color="black", lw=1.6, zorder=4)
        # 95th percentile of the null: dashed, for reference
        ax.axvline(np.percentile(d_null, 95), color="black", lw=0.8,
                   ls=(0, (4, 3)), zorder=3)

        # All annotations go UPPER-LEFT: the left tail is empty in every panel,
        # while the observed line (right for gains) and the dashed 95th pctile
        # (always right) live on the right. This is what was colliding before.
        outside = obs > d_null.max()
        pstr = "p < .001" if p <= (1 / (N_PERM + 1)) else f"p = {p:.3f}".replace("0.", ".")
        ax.text(0.04, 0.95, f"S{s}", transform=ax.transAxes,
                ha="left", va="top", fontsize=12,
                fontweight="bold" if is_fail else "normal")
        ax.text(0.04, 0.79, pstr, transform=ax.transAxes,
                ha="left", va="top", fontsize=8.5, color="black")
        if outside:
            ax.text(0.04, 0.66, "outside null", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8.5, color="black",
                    style="italic")

        ax.set_xlim(xlim)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("black")

    # shared axis labels
    for ax in axes[-1, :]:
        ax.set_xlabel("Δκ  (FBCSP − CSP)")
    fig.text(0.015, 0.5, "permutation count", rotation=90,
             va="center", fontsize=13)

    # ONE boxed legend, in the empty strip ABOVE the grid, top-right.
    # A figure-level legend so it never overlaps any panel's histogram.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="black", lw=1.6, label="observed gain"),
        Line2D([0], [0], color="black", lw=0.8, ls=(0, (4, 3)),
               label="null 95th pctile"),
    ]
    fig.legend(handles=handles, loc="upper right",
               bbox_to_anchor=(0.98, 0.995), ncol=2,
               frameon=True, edgecolor="black", fancybox=False,
               framealpha=1.0, borderpad=0.5, columnspacing=1.4,
               handlelength=1.8)

    # top margin left open for the legend strip
    fig.subplots_adjust(left=0.085, right=0.98, top=0.93, bottom=0.075,
                        hspace=0.20, wspace=0.10)
    save_pub("phase3b_null_distributions")
    return fig


def report(df, nulls):
    print("Figure 4 -- phase3b (variant A) null distributions")
    print("=" * 60)
    print(f"{'subj':>5} {'observed':>10} {'null max':>10} {'#>=obs':>8}  where")
    for s in range(1, 10):
        obs = df.loc[s, "delta"]
        nmax = nulls[s].max()
        nge = int((nulls[s] >= obs).sum())
        where = "OUTSIDE null" if obs > nmax else "inside null"
        star = "  <-- only one" if (obs > nmax) else ""
        print(f"S{s:<4} {obs:+10.4f} {nmax:+10.4f} {nge:>8}  {where}{star}")
    outside = [s for s in range(1, 10) if df.loc[s, "delta"] > nulls[s].max()]
    print(f"\nsubjects whose observed gain is beyond the entire null: {outside}")
    print("wrote phase3b_null_distributions.pdf / .tif / .png")


if __name__ == "__main__":
    df, nulls = load()
    figure(df, nulls)
    report(df, nulls)
