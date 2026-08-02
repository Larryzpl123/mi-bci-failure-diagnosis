"""
plot_common.py -- shared figure machinery for any dataset.

WHY THIS EXISTS
---------------
plot_figure2/3/4_*.py hardcode 2a: the low-performer set {2, 5, 6}, a 3x3 panel grid,
axis limits (0.20, 0.98) and (0.225, 0.755), and a hand-tuned label-offset dict. Point any
of them at a 12-subject 2-class dataset and they do not crash. They produce a figure that
bolds the wrong subjects, clips half the points off the axes, and captions itself as if
nothing happened. A figure that silently relabels itself is worse than no figure, and this
project's own hard rule 2 is that a figure never transcribes a result.

So everything 2a-specific becomes either derived from the data or an explicit registry
entry, and the one thing that is NEITHER derivable nor safe to guess -- which subjects
count as low performers -- makes the plotter refuse rather than assume.

The house style is unchanged: _figstyle.apply() is imported, not reimplemented, so the
archived figures stay byte-comparable.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _figstyle                                                     # noqa: E402


def apply():
    _figstyle.apply()


def save(fig, stem, out_dir="figures"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_dir}/{stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {out_dir}/{stem}.png / .pdf")


def fig_dir(spec):
    """2a keeps the flat figures/ layout because those files are archived."""
    return "figures" if spec.legacy_paths else f"figures/{spec.key}"


# ---------------------------------------------------------------------------
# Low performers
# ---------------------------------------------------------------------------
def kappa_at_accuracy(acc, n_classes):
    """
    Convert an accuracy criterion to kappa at the given chance level.
    kappa = (acc - 1/C) / (1 - 1/C). The literature's 70% usability criterion is
    kappa .600 at 4 classes and kappa .400 at 2, so a single kappa threshold cannot
    be shared across datasets with different class counts.
    """
    chance = 1.0 / n_classes
    return (acc - chance) / (1.0 - chance)


def suggest_low(p1, n_classes, key=""):
    """
    Print everything needed to CHOOSE a low-performer set, and choose nothing.

    Prints the sorted kappas, every gap between adjacent subjects, and what three
    candidate rules would select. On 2a none of the automatic rules reproduces the
    published {2, 5, 6}, which is exactly why this function does not pick.
    """
    d = p1["kappa"].sort_values()
    subs = d.index.to_numpy()
    k = d.to_numpy()
    gaps = np.diff(k)

    print(f"\n{'=' * 68}")
    print(f"LOW-PERFORMER CANDIDATES{(' -- ' + key) if key else ''}")
    print(f"{'=' * 68}")
    print(f"{'rank':>4} {'subj':>5} {'kappa':>8}   gap to next")
    for i, (s, v) in enumerate(zip(subs, k)):
        g = f"{gaps[i]:.3f}" if i < len(gaps) else ""
        mark = "  <-- largest gap" if i < len(gaps) and gaps[i] == gaps.max() else ""
        print(f"{i+1:>4} {int(s):>5} {v:>8.3f}   {g:>6}{mark}")

    thr = kappa_at_accuracy(0.70, n_classes)
    below = sorted(int(s) for s, v in zip(subs, k) if v < thr)
    print(f"\nrule A  70% accuracy criterion at {n_classes} classes -> kappa < {thr:.3f}")
    print(f"        selects {below}  ({len(below)} of {len(k)})")

    i = int(np.argmax(gaps))
    print(f"\nrule B  largest gap ({gaps.max():.3f}, between S{int(subs[i])} and "
          f"S{int(subs[i+1])})")
    print(f"        selects {sorted(int(s) for s in subs[:i+1])}")

    for n in (3, 4):
        if n < len(k):
            print(f"\nrule C  bottom {n} by kappa")
            print(f"        selects {sorted(int(s) for s in subs[:n])}")

    print(f"\n{'=' * 68}")
    print("Pick one, state the rule in Methods, and record it as low_performers=(...)")
    print("in bci_datasets.py. On 2a the published set is (2, 5, 6): the cluster at")
    print("kappa ~ .27, separated from S4 (.394) by .112. Note that rule A selects six")
    print("subjects there and rule B selects four, so the published set is a stated")
    print("choice, not an automatic one. Whatever you choose here, it must be the same")
    print("KIND of choice, and the manuscript must say which.")
    print("=" * 68)


def low_performers(spec, p1):
    """Return the registry's low-performer set, or fail with instructions."""
    if spec.low_performers is None:
        suggest_low(p1, spec.n_classes, spec.key)
        raise SystemExit(
            f"\nFAIL: bci_datasets.py has low_performers=None for {spec.key!r}.\n"
            f"The figures mark and bold these subjects, so guessing would produce a\n"
            f"figure that captions itself wrongly. Choose from the rules above, add\n"
            f"    low_performers=(...),\n"
            f"to the {spec.key} entry, and re-run.")
    missing = [s for s in spec.low_performers if s not in p1.index]
    if missing:
        raise SystemExit(f"FAIL: low_performers {missing} are not in "
                         f"{spec.key}'s phase1 results (subjects {list(p1.index)})")
    return list(spec.low_performers)


# ---------------------------------------------------------------------------
# Scatter label placement
# ---------------------------------------------------------------------------
_CANDIDATES = [(7, -3), (7, 6), (-16, 6), (-16, -8), (7, -11),
               (-4, 10), (-4, -13), (14, 0), (-22, 0)]


def auto_offsets(x, y, ax, fixed=None, pad_pts=13.0):
    """
    Place point labels without collisions, deterministically.

    For each point, try a fixed candidate list of offsets in display points and keep
    the first whose label anchor is at least `pad_pts` from every data point and from
    every label already placed. Falls back to the least-bad candidate. Any subject in
    `fixed` keeps its hand-tuned offset and is placed first, so a registry override
    always wins and the rest arrange themselves around it.

    Deterministic by construction: no randomness, no iteration to convergence. Two runs
    of the same data give the same figure, which matters because these figures are
    archived and diffed.
    """
    fixed = dict(fixed or {})
    order = list(range(len(x)))
    # Work in display coordinates so "points" means points.
    # transData.transform takes (N, 2) and returns (N, 2); wrapping it in another
    # column_stack transposes it and silently broadcasts wrong. Verified by rendering.
    pts = np.asarray(ax.transData.transform(np.column_stack([np.asarray(x, float),
                                                             np.asarray(y, float)])))
    placed = []
    out = {}

    idx_fixed = [i for i in order if i in fixed]
    for i in idx_fixed:
        out[i] = fixed[i]
        placed.append(pts[i] + np.array(fixed[i], dtype=float))

    for i in [j for j in order if j not in fixed]:
        best, best_score = _CANDIDATES[0], -np.inf
        for cand in _CANDIDATES:
            anchor = pts[i] + np.array(cand, dtype=float)
            d_pts = np.linalg.norm(pts - anchor, axis=1)
            d_pts[i] = np.inf                       # its own point does not count
            d_lab = (min(np.linalg.norm(np.array(placed) - anchor, axis=1))
                     if placed else np.inf)
            score = min(d_pts.min(), d_lab)
            if score >= pad_pts:
                best, best_score = cand, score
                break
            if score > best_score:
                best, best_score = cand, score
        out[i] = best
        placed.append(pts[i] + np.array(best, dtype=float))
    return out


def padded_limits(v, frac=0.09):
    lo, hi = float(np.min(v)), float(np.max(v))
    pad = (hi - lo) * frac if hi > lo else max(abs(hi), 1.0) * frac
    return lo - pad, hi + pad


def grid_shape(n, max_cols=4):
    """Panel grid for n subjects. 9 -> 3x3 (2a's archived layout), 12 -> 3x4."""
    if n == 9:
        return 3, 3
    cols = min(max_cols, int(np.ceil(np.sqrt(n))))
    rows = int(np.ceil(n / cols))
    return rows, cols


def fmt_p(p, n_perm=1000):
    floor = 1.0 / (n_perm + 1)
    return "p < .001" if p <= floor + 1e-12 else f"p = {p:.3f}".replace("0.", ".")


def fisher_ci(r, n, alpha=0.05):
    import math
    from scipy.stats import norm
    if n < 4:
        return float("nan"), float("nan")
    z, se = math.atanh(r), 1.0 / math.sqrt(n - 3)
    c = norm.ppf(1 - alpha / 2)
    return math.tanh(z - c * se), math.tanh(z + c * se)
