#!/usr/bin/env python3
"""
check_draft_citations.py -- validate author-date citations in a plain-text draft against
refs_source.py, and flag scaffold language that got pasted into the manuscript.

WHY THIS EXISTS
---------------
The first Intro + Related Work draft contained NINE wrong citation forms out of 42, every
one of them mechanical: a two-author paper written as "et al.", a first-author surname
misspelled, a missing disambiguation letter, a co-authored paper credited to one name. None
would be caught by reading, because they all look right.

audit_manuscript.py runs the same check on the built .docx, which is too late in the loop
while the text is still in a scratch file. This runs on a .txt or .md in a second.

    python check_draft_citations.py draft.txt
    python check_draft_citations.py draft.txt --list-uncited

Exit code 0 = every citation resolves and no scaffold language remains.

BUG HISTORY -- read this before touching the regexes.
v1 of this file reported three FALSE POSITIVES on a draft that was in fact correct:
  1. "(Ramoser et al., 2000; Blankertz et al., 2008)" -- a legitimate grouped citation,
     rejected because the index held only single citations.
  2. "(Ang et al., 2008; Ang et al., 2012)" -- same cause.
  3. "Cueva et al. (2025)" -- the pattern matched the TAIL of "Marissens Cueva et al.
     (2025)", because the surname is two words and the pattern could start at any capital.
A checker that cries wolf is worse than no checker: it trains you to ignore it. So the
surname pattern now spans multiple capitalised words (greedy, left to right, which
eliminates the tail match), grouped citations are split and validated part by part, the
Elsevier same-author shorthand "(Ang et al., 2008, 2012)" is accepted, and any atom that
fails is retried after dropping leading capitalised words, which absorbs a sentence-initial
capital being swallowed by the greedy surname ("Recently Duan et al. (2026)").
"""
import argparse
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refs_source import REFS                                     # noqa: E402
from gen_references import assign_letters, cite                  # noqa: E402

# Citation matching is shared with audit_manuscript.py so the two cannot drift.
# It used to be duplicated here; the grouped-citation fix landed in only one copy.
import cite_match                                                  # noqa: E402
NARR, PAREN = cite_match.NARR, cite_match.PAREN

SCAFFOLD = [
    "stated fairly", "stated as a feature", "the worked example is", "not a defect",
    "if the reviewer", "honest move", "a reviewer holding", "i need to be explicit",
    "does not survive", "defusing that", "will be compared against", "invites the criticism",
    "to apologise for", "to apologize for", "single strongest argument", "must not say",
    "land on:", "must establish",
]


def build_index(ordered):
    known, by_fy = {}, {}
    for r in ordered:
        known[cite(r, narrative=True)] = r
        known[cite(r)] = r
        by_fy.setdefault((r["authors"][0][0].lower(), r["year"]), []).append(r)
    return known, by_fy


def suggest(s, by_fy):
    out = []
    for atom in cite_match.atoms(s):
        body = atom[1:-1] if atom.startswith("(") else atom
        m = re.search(r"(19|20)\d{2}", body)
        if not m:
            continue
        yr = int(m.group(0))
        fam = re.match(r"[A-Z][\w'’\-À-ɏ]*", body)
        fam = fam.group(0).lower() if fam else ""
        hits = list(by_fy.get((fam, yr), []))
        if not hits:
            flat = fam.replace("-", "").replace("'", "")
            for (f, y), rs in by_fy.items():
                if y != yr:
                    continue
                g = f.replace("-", "").replace("'", "")
                if g == flat or g.startswith(flat[:5]) or flat.startswith(g[:5]):
                    hits += rs
        out += hits
    seen, uniq = set(), []
    for r in out:
        if r["key"] not in seen:
            seen.add(r["key"])
            uniq.append(r)
    return uniq


def scaffold_hits(txt):
    low, out = txt.lower(), []
    for phrase in SCAFFOLD:
        start = 0
        while (i := low.find(phrase, start)) != -1:
            line = txt.count("\n", 0, i) + 1
            a, b = max(0, i - 55), min(len(txt), i + len(phrase) + 45)
            out.append((line, phrase, txt[a:b].replace("\n", " ")))
            start = i + 1
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--list-uncited", action="store_true")
    args = ap.parse_args()

    txt = Path(args.draft).read_text(encoding="utf-8")
    ordered = assign_letters(REFS)
    known, by_fy = build_index(ordered)

    found = [(m.group(0), m.start()) for m in NARR.finditer(txt)]
    found += [(m.group(0), m.start()) for m in PAREN.finditer(txt)]
    found.sort(key=lambda x: x[1])

    good, bad, seen = 0, [], set()
    for s, pos in found:
        if cite_match.resolves(s, known):
            good += 1
            continue
        if s in seen:
            continue
        seen.add(s)
        bad.append((txt.count("\n", 0, pos) + 1, s, suggest(s, by_fy)))

    print("=" * 78)
    print(f"CITATION CHECK -- {args.draft}")
    print("=" * 78)
    for line, s, hits in bad:
        print(f"  line {line:<4} WRONG   {s}")
        if hits:
            for r in hits:
                print(f"              should be   {cite(r, narrative=True)}"
                      f"   /   {cite(r)}     [{r['key']}]")
        else:
            print( "              NO MATCH in refs_source.py -- the reference is missing "
                   "from the bibliography, or the name/year is wrong")
        print()

    cited = {r["key"] for r in ordered
             if cite(r, narrative=True) in txt or cite(r) in txt}
    print("-" * 78)
    print(f"{good + len(bad)} citations found | {good} resolve | {len(bad)} wrong")
    print(f"{len(cited)} distinct references cited "
          f"({len([r for r in ordered if r['tier'] != 'W'])} available in refs_source)")

    scaf = scaffold_hits(txt)
    if scaf:
        print()
        print("SCAFFOLD LANGUAGE -- writing instructions pasted into the manuscript:")
        for line, phrase, ctx in scaf:
            print(f"  line {line:<4} {phrase!r}")
            print(f"           ...{ctx}...")

    if args.list_uncited:
        print("\nIn refs_source but not cited here:")
        for r in ordered:
            if r["tier"] != "W" and r["key"] not in cited:
                print(f"  {r['key']:<22} {cite(r)}")

    sys.exit(1 if (bad or scaf) else 0)


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass
    main()
