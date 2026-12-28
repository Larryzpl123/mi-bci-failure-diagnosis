"""
Label-order check (2026-12-25). Read-only; prints only, writes nothing.
WHY: the Universal Brain Model paper (Meta FAIR, Dec 2026, appendix C.2) names "the order of the classes in the
recordings of several NeuralBench-EEG motor imagery datasets" as a shortcut. If trials of one class are recorded in
blocks, randomised-fold within-session CV (phases 3g, 3q) can be inflated by slow drift. This checks, per session,
whether the cue sequence looks randomly interleaved: Wald-Wolfowitz runs test (2 classes), longest same-class run,
and class share in the first vs second half. Uses trial markers only (no filtering, no epoching).
Run on the Mac, repo root, bci-rev env, for subjects whose data are on disk:
    python notes/label_order_check.py --dataset bnci2015_001 --subjects 11
    python notes/label_order_check.py --dataset lee2019_mi --subjects 5,12,13,15,17,20,22,30,35,50
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bci_datasets, bci_pipeline as P, run_phase as R


def runs_test(y):
    c = np.unique(y)
    if len(c) != 2:
        return None
    n1, n2 = int((y == c[0]).sum()), int((y == c[1]).sum()); n = n1 + n2
    runs = 1 + int((y[1:] != y[:-1]).sum())
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    z = (runs - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return runs, mu, z, p


def longest_run(y):
    best = cur = 1
    for a, b in zip(y[:-1], y[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--subjects", required=True)
    a = ap.parse_args(); P.preflight()
    spec = bci_datasets.get(a.dataset); ds = R._dataset(spec)
    print(f"{'subj':>5} {'sess':>5} {'n':>4} {'runs':>5} {'expect':>7} {'z':>6} {'p':>7} {'maxrun':>6}  first-half share / second-half share")
    for s in [int(x) for x in a.subjects.split(",")]:
        d = R._prepare(spec, s, ds)
        for name, raw in (("train", d["raw_tr"]), ("test", d["raw_te"])):
            ev, _ = P.raw_events(raw)
            if not np.all(np.diff(ev[:, 0]) > 0):
                raise SystemExit(f"S{s} {name}: events not in time order")
            y = ev[:, -1]; h = len(y) // 2; c0 = np.unique(y)[0]
            rt = runs_test(y)
            r = f"{rt[0]:>5} {rt[1]:>7.1f} {rt[2]:>+6.2f} {rt[3]:>7.4f}" if rt else "   (not 2-class)"
            print(f"  S{s:<3} {name:>5} {len(y):>4} {r} {longest_run(y):>6}  "
                  f"{(y[:h] == c0).mean():.2f} / {(y[h:] == c0).mean():.2f}")
    print("\nRead: a randomly interleaved 2-class sequence gives z near 0 and a longest run of a few trials. Strong")
    print("blocking gives z << 0 (far fewer runs than expected) and long same-class runs.")


if __name__ == "__main__":
    main()
