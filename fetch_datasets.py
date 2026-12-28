#!/usr/bin/env python3
"""
fetch_datasets.py -- generate a resumable download plan for the second and third MOABB
datasets, and drop the files exactly where MOABB expects them.

WHY THIS EXISTS
---------------
MOABB downloads through pooch, and pooch has NO RESUME AND NO RETRY. Verified in pooch
1.9.0: HTTPDownloader.__call__ issues a plain requests.get(url, stream=True) with no Range
header, stream_download() wraps it in a NamedTemporaryFile, and the context manager's
`finally` DELETES that temp file on any exception. MOABB's data_dl calls pooch.retrieve()
without retry_if_failed, so it is one attempt, zero retries. A 609 MB file that dies at 80%
loses all 487 MB and starts over.

All three hosts DO support byte ranges (verified: HTTP 206 with Accept-Ranges: bytes from
Wasabi Tokyo, lampx.tugraz.at, and zenodo.org). So the fix is to bypass MOABB's downloader
entirely, fetch with a real download manager, and pre-seed MOABB's cache.

MOABB then finds the files and never touches the network. Verified in
moabb/datasets/download.py data_dl():

    if not destination.is_file() or force_update:
        known_hash = None
    else:
        known_hash = file_hash(str(destination))   # hashes YOUR file
    retrieve(url, known_hash, ...)

pooch's download_action() sees the file exists and its hash matches the hash it was just
given, returns "fetch", and skips the network. There is no upstream checksum manifest to
satisfy, so a manually downloaded file is accepted as long as the path and filename match
byte for byte.

MEASURED SIZES (every URL HEAD-requested individually on 2026-07-29, exact byte totals):
    Lee2019_MI      108 files    64,847,432,285 B  = 64.85 GB   Wasabi Tokyo (AS395717)
    BNCI2015_001     28 files     1,829,852,797 B  =  1.83 GB   TU Graz, Austria
    Zhou2020         20 files    17,605,428,639 B  = 17.61 GB   Zenodo, CERN Geneva
                                 ^ plus ~70 GB extracted; MOABB does NOT delete the zips

NO CHINA MIRROR EXISTS. MOABB <= v1.0.0 used ftp://parrot.genomics.cn/gigadb/ (BGI Shenzhen)
and it was deliberately removed in v1.1.0 (changelog: "Fix download link for GigaDB Cho2017
and Lee2019 datasets", gh:621). That host now returns a 503 gateway error over HTTP. CNGBdb
(ftp.cngb.org, Beijing) does NOT mirror GigaDB -- its /pub/ listing has six directories and
none is gigadb. GigaDB's own API returns Wasabi URLs for 100/100 files sampled. ScienceDB,
ModelScope, Baidu AI Studio and hf-mirror were all queried and have none of these datasets.

Usage:
    python fetch_datasets.py --dataset bnci2015_001 --plan
    python fetch_datasets.py --dataset lee2019_mi --subjects 1-10 --plan
    python fetch_datasets.py --dataset lee2019_mi --aria2 > lee2019.txt
    aria2c -c -x8 -s8 -j2 -i lee2019.txt
    python fetch_datasets.py --dataset lee2019_mi --check
"""
import argparse
import signal
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Cache layout. These paths were derived by simulating MNE's _url_to_local_path
# plus MOABB's _sanitize_path, NOT guessed. The literal "~bci" directory in the
# BNCI path is correct and is not a home-directory reference.
# ---------------------------------------------------------------------------
LEE_URL = ("https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/"
           "10.5524/100001_101000/100542/session{s}/s{n}/sess{s:02d}_subj{n:02d}_EEG_MI.mat")
LEE_REL = ("MNE-lee2019-mi-data/gigadb-datasets/live/pub/10.5524/100001_101000/100542/"
           "session{s}/s{n}/sess{s:02d}_subj{n:02d}_EEG_MI.mat")

BNCI_URL = "https://lampx.tugraz.at/~bci/database/001-2015/S{n:02d}{r}.mat"
BNCI_REL = "MNE-bnci-data/~bci/database/001-2015/S{n:02d}{r}.mat"
# Subjects 8-11 have a third run C; the rest have A and B only. Confirmed against
# moabb/datasets/bnci/bnci_2015.py and by HEAD-requesting S08C.mat (65.5 MB, HTTP 200).
BNCI_RUNS = {n: ("A", "B", "C") if n in (8, 9, 10, 11) else ("A", "B") for n in range(1, 13)}

ZHOU_URL = "https://zenodo.org/records/18988317/files/S{n:02d}.zip"
ZHOU_REL = "MNE-zhou2020-data/zenodo/18988317/S{n:02d}.zip"


def lee_files(subjects):
    for n in subjects:
        for s in (1, 2):
            yield LEE_URL.format(s=s, n=n), LEE_REL.format(s=s, n=n)


def bnci_files(subjects):
    for n in subjects:
        for r in BNCI_RUNS[n]:
            yield BNCI_URL.format(n=n, r=r), BNCI_REL.format(n=n, r=r)


def zhou_files(subjects):
    for n in subjects:
        yield ZHOU_URL.format(n=n), ZHOU_REL.format(n=n)


SETS = {
    "lee2019_mi":   dict(gen=lee_files,  subjects=range(1, 55), gb=64.85,
                         host="Wasabi Tokyo (s3.ap-northeast-1.wasabisys.com)"),
    "bnci2015_001": dict(gen=bnci_files, subjects=range(1, 13), gb=1.83,
                         host="TU Graz, Austria (lampx.tugraz.at)"),
    "zhou2020":     dict(gen=zhou_files, subjects=range(1, 21), gb=17.61,
                         host="Zenodo, CERN Geneva"),
}


def mne_data_root():
    """Where MOABB will look. Honours MNE_DATA, else ~/mne_data."""
    env = os.environ.get("MNE_DATA")
    if env:
        return Path(env).expanduser()
    try:
        from mne import get_config
        cfg = get_config("MNE_DATA", None)
        if cfg:
            return Path(cfg).expanduser()
    except Exception:                                              # noqa: BLE001
        pass
    return Path.home() / "mne_data"


def parse_subjects(spec, default):
    if not spec:
        return list(default)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(SETS))
    ap.add_argument("--subjects", help="e.g. 1-10 or 1,3,5. Default: all.")
    ap.add_argument("--plan", action="store_true", help="human-readable summary")
    ap.add_argument("--aria2", action="store_true", help="aria2c -i input file, to stdout")
    ap.add_argument("--check", action="store_true", help="which files are already present")
    args = ap.parse_args()

    spec = SETS[args.dataset]
    subs = parse_subjects(args.subjects, spec["subjects"])
    files = list(spec["gen"](subs))
    root = mne_data_root()

    if args.aria2:
        # aria2c input format: URL on one line, indented options on the next.
        # -c gives resume, -x8 -s8 give 8 connections per file. Both matter here
        # because MOABB's own downloader has neither.
        for url, rel in files:
            dest = root / rel
            print(url)
            print(f"  dir={dest.parent}")
            print(f"  out={dest.name}")
        return

    if args.check:
        have = miss = 0
        have_b = 0
        for url, rel in files:
            p = root / rel
            if p.is_file() and p.stat().st_size > 0:
                have += 1
                have_b += p.stat().st_size
            else:
                miss += 1
                print(f"  MISSING  {p}")
        print("-" * 70)
        print(f"{have}/{len(files)} present ({have_b/1e9:.2f} GB), {miss} missing")
        if miss == 0:
            print("MOABB will hash these and skip the network entirely.")
        sys.exit(1 if miss else 0)

    # --plan (default)
    frac = len(files) / sum(1 for _ in spec["gen"](spec["subjects"]))
    print("=" * 74)
    print(f"{args.dataset}   {len(subs)} subjects, {len(files)} files")
    print("=" * 74)
    print(f"host          {spec['host']}")
    print(f"download      ~{spec['gb']*frac:.2f} GB")
    if args.dataset == "zhou2020":
        print(f"disk needed   ~{spec['gb']*frac:.1f} GB zips + ~{spec['gb']*frac*4:.0f} GB "
              f"extracted (MOABB does not delete the zips; you can, see below)")
    print(f"cache root    {root}")
    print()
    print("Steps:")
    print(f"  1.  python fetch_datasets.py --dataset {args.dataset}"
          f"{' --subjects ' + args.subjects if args.subjects else ''} --aria2 > dl.txt")
    print( "  2.  aria2c -c -x8 -s8 -j2 -i dl.txt")
    print( "         -c  resume a partial file (pooch cannot; this is the whole point)")
    print( "         -x8 -s8  eight connections per file")
    print( "         -j2 two files at a time; raise if the link is fast and stable")
    print(f"  3.  python fetch_datasets.py --dataset {args.dataset} --check")
    print( "  4.  In Python, use get_data(), NOT download():")
    print( "         MOABB's BaseDataset.download() tries NEMAR first, which resolves to")
    print( "         nemar.s3.us-east-2.amazonaws.com (AWS Ohio) -- the worst possible")
    print( "         route from China. get_data() calls _get_single_subject_data ->")
    print( "         data_path directly and never touches NEMAR.")
    print()
    if args.dataset == "zhou2020":
        print("Zhou2020 shortcut: data_path short-circuits BEFORE contacting Zenodo if")
        print("MNE-zhou2020-data/S01/session_1/*.npz already exists. So you can extract the")
        print("zips yourself and DELETE them, saving ~17.6 GB.")
        print()
    print("Proxy: MOABB and pooch use requests, so HTTPS_PROXY / HTTP_PROXY are honoured")
    print("if you do end up needing a tunnel. There is no MOABB-level mirror setting;")
    print("that was checked in the source, nothing exists.")
    print()
    print("Before committing to the full download, measure one file:")
    u, _ = files[0]
    print(f"  curl -o /dev/null -w 'avg %{{speed_download}} B/s, %{{time_total}} s\\n' '{u}'")
    print("  Divide the total by that rate. Do not guess the wall-clock from anyone's")
    print("  estimate including mine; the only number that matters is your own line.")


if __name__ == "__main__":
    # Do not traceback when piped into head/less.
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
