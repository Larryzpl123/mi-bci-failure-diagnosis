#!/usr/bin/env python3
"""
test_stim_loader.py -- the 2026-07-30 Lee2019 epoching failure, pinned so it cannot come
back, and so the fix cannot silently change the two datasets that were already analysed.

THE FAILURE
-----------
    ValueError: max() arg is an empty sequence      (mne/epochs.py, inside Epochs.__init__)

That message named neither the dataset nor the cause. The cause was two files away:
load_raw_session did raw.pick(picks="eeg"), which drops the stim channel, and Lee2019's
Raw carries its trial markers ONLY in a stim channel -- it has no annotations at all.
So by the time epoch_band called events_from_annotations there was nothing left to find,
the event array was empty, and MNE failed on an unrelated-looking line.

WHAT IS ASSERTED
----------------
  1. ANNOTATION PATH IS UNCHANGED. 2a and BNCI2015-001 were already analysed and their
     numbers are in the submitted manuscript. A raw with annotations must come back with
     the same channels, the same codes and the same trial counts as before the fix. This
     is the test that matters most: the fix is worthless if it moves a published number.
  2. Annotations WIN over stim when a raw somehow has both, so a dataset that gains a
     stim channel in a future MOABB release does not silently switch code conventions.
  3. STIM PATH WORKS. Markers survive load_raw_session, epoch_band finds them, and the
     returned X contains EEG channels ONLY -- a stim channel leaking into X would be fed
     to CSP as if it were brain data.
  4. A raw with NEITHER marker source raises immediately, naming the problem, instead of
     returning zero trials and failing somewhere unrelated.
  5. The stim path is byte-identical to MOABB's own find_events(shortest_event=0) call,
     so this pipeline sees exactly the events MOABB's published benchmarks see.

    python test_stim_loader.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mne                                                          # noqa: E402
import bci_pipeline as P                                            # noqa: E402

mne.set_log_level("ERROR")

SFREQ = 250.0
N_TRIALS = 20           # 10 per class
ONSETS = np.arange(N_TRIALS) * 4.0 + 2.0          # seconds, 4 s apart
CODES = np.array([1, 2] * (N_TRIALS // 2))
NAMES = {1: "left_hand", 2: "right_hand"}
N_EEG = 5
DUR = float(ONSETS[-1] + 6.0)


def _eeg_data(seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N_EEG, int(DUR * SFREQ))) * 1e-6


def make_annotated(seed=0):
    info = mne.create_info([f"E{i}" for i in range(N_EEG)], SFREQ, "eeg")
    raw = mne.io.RawArray(_eeg_data(seed), info)
    raw.set_annotations(mne.Annotations(onset=ONSETS,
                                        duration=np.zeros(N_TRIALS),
                                        description=[NAMES[c] for c in CODES]))
    return {"0run": raw}


def make_stim(seed=0, both=False):
    """A MOABB .mat-style raw: EEG + a single-sample-pulse stim channel, no annotations."""
    n = int(DUR * SFREQ)
    stim = np.zeros((1, n))
    for onset, code in zip(ONSETS, CODES):
        stim[0, int(round(onset * SFREQ))] = code       # ONE sample wide, as MOABB writes
    info = mne.create_info([f"E{i}" for i in range(N_EEG)] + ["STI 014"], SFREQ,
                           ["eeg"] * N_EEG + ["stim"])
    raw = mne.io.RawArray(np.vstack([_eeg_data(seed), stim]), info)
    if both:
        raw.set_annotations(mne.Annotations(onset=ONSETS, duration=np.zeros(N_TRIALS),
                                            description=[NAMES[c] for c in CODES]))
    return {"0run": raw}


def make_bare(seed=0):
    info = mne.create_info([f"E{i}" for i in range(N_EEG)], SFREQ, "eeg")
    return {"0run": mne.io.RawArray(_eeg_data(seed), info)}


FAILS = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def main():
    print("=" * 74)
    print("1. ANNOTATION PATH UNCHANGED  (2a / BNCI2015-001 -- published numbers)")
    print("=" * 74)
    raw_a = P.load_raw_session(make_annotated())
    check("stim channel absent, EEG only", raw_a.ch_names == [f"E{i}" for i in range(N_EEG)],
          f"{raw_a.ch_names}")
    ev, src = P.raw_events(raw_a)
    check("marker source is annotations", src == "annotations")
    Xa, ya = P.epoch_band(raw_a, 8.0, 30.0, resample_hz=None)
    cls, cnt = np.unique(ya, return_counts=True)
    check("codes are the alphabetical 1,2", cls.tolist() == [1, 2], f"{cls.tolist()}")
    check("10 trials per class", cnt.tolist() == [10, 10], f"{cnt.tolist()}")
    check("X is (20, 5, n)", Xa.shape[:2] == (20, N_EEG), f"{Xa.shape}")

    print()
    print("=" * 74)
    print("2. ANNOTATIONS WIN WHEN BOTH SOURCES EXIST")
    print("=" * 74)
    raw_b = P.load_raw_session(make_stim(both=True))
    check("stim dropped because annotations exist",
          "STI 014" not in raw_b.ch_names, f"{raw_b.ch_names}")
    _, src_b = P.raw_events(raw_b)
    check("marker source is annotations", src_b == "annotations")
    Xb, yb = P.epoch_band(raw_b, 8.0, 30.0, resample_hz=None)
    check("identical to the annotation-only raw", np.array_equal(Xa, Xb) and
          np.array_equal(ya, yb))

    print()
    print("=" * 74)
    print("3. STIM PATH  (Lee2019)")
    print("=" * 74)
    raw_c = P.load_raw_session(make_stim())
    check("stim channel SURVIVES load_raw_session", "STI 014" in raw_c.ch_names,
          f"{raw_c.ch_names}")
    ev_c, src_c = P.raw_events(raw_c)
    check("marker source is stim", src_c == "stim")
    check("all 20 markers found", len(ev_c) == N_TRIALS, f"{len(ev_c)} events")
    Xc, yc = P.epoch_band(raw_c, 8.0, 30.0, resample_hz=None)
    cls_c, cnt_c = np.unique(yc, return_counts=True)
    check("codes 1,2 from the stim values", cls_c.tolist() == [1, 2], f"{cls_c.tolist()}")
    check("10 trials per class", cnt_c.tolist() == [10, 10], f"{cnt_c.tolist()}")
    check("X has EEG channels ONLY, stim not fed to CSP",
          Xc.shape[1] == N_EEG, f"{Xc.shape}")
    check("same shape as the annotation path", Xc.shape == Xa.shape,
          f"{Xc.shape} vs {Xa.shape}")

    print()
    print("=" * 74)
    print("4. NO MARKERS AT ALL -> LOUD FAILURE, NOT ZERO TRIALS")
    print("=" * 74)
    try:
        P.load_raw_session(make_bare())
        check("raises RuntimeError", False, "returned normally")
    except RuntimeError as e:
        check("raises RuntimeError", True, str(e)[:60] + "...")
    except Exception as e:                                          # noqa: BLE001
        check("raises RuntimeError", False, f"raised {type(e).__name__} instead")

    print()
    print("=" * 74)
    print("5. THE STIM PATH MATCHES MOABB'S OWN CALL")
    print("=" * 74)
    moabb_call = mne.find_events(raw_c, shortest_event=0, verbose=False)
    check("identical to find_events(shortest_event=0)", np.array_equal(ev_c, moabb_call),
          f"{len(moabb_call)} events")
    default = mne.find_events(raw_c, verbose=False)
    print(f"  note  MNE's default shortest_event=2 finds {len(default)} here; on this "
          f"synthetic\n        pulse train it agrees, so the explicit 0 is insurance "
          f"against a default\n        changing, not a fix for an observed loss.")

    print()
    print("=" * 74)
    print(f"{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    print("=" * 74)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
