#!/usr/bin/env python3
"""
convert_citations.py -- rewrite build_bci_docx.js from numeric [n] citations to
Journal of Neuroscience Methods author-date (Harvard) citations.

WHY THIS IS A SCRIPT AND NOT A HAND EDIT
----------------------------------------
The body text is about to be substantially rewritten (a new Related Work section, a second
dataset, a reference list going from 13 to ~50). Hand-converting the current body would be
thrown away. What survives is the conversion RULE, so it lives here and can be re-run on
whatever the body says next.

WHAT IT DOES
------------
Three transformations, in this order, applied only to the JS string literals that carry body
text (the `refs` array itself is replaced wholesale, not rewritten in place):

  1. NARRATIVE  "Vidaurre and Blankertz [4] went further"
                -> "Vidaurre and Blankertz (2010) went further"
     Detected when the text immediately before the bracket already names the author(s).
     This is the case a naive regex gets wrong, producing "Vidaurre and Blankertz
     (Vidaurre and Blankertz, 2010)".

  2. GROUPED    "Dataset 2a [9], [10]"  ->  "Dataset 2a (Brunner et al., 2008; Tangermann
                et al., 2012)"
     Elsevier orders multiple citations chronologically, so the script re-orders them; the
     source order "[11], [7]" is NOT preserved, deliberately.

  3. SIMPLE     "Riemannian classification [1]"  ->  "Riemannian classification (Wang et
                al., 2021)"

SAFETY
------
- Writes build_bci_docx.js.bak before touching anything, and refuses to run if a .bak
  already exists (so a second run cannot destroy the original).
- --dry-run prints every proposed change with context and writes nothing. Use it first.
- Any [n] with no entry in refs_source is left ALONE and reported as a failure. A silent
  drop is how a citation disappears without anyone noticing.
- Reports every narrative conversion separately, because those are the ones where the
  surrounding sentence may still need a human to read it. Converting "[4] showed" into
  "Vidaurre and Blankertz (2010) showed" is mechanical; converting "as shown in [4]" into
  "as shown in Vidaurre and Blankertz (2010)" reads worse than "(Vidaurre and Blankertz,
  2010)" and is flagged for review rather than guessed at.

Usage:
    python convert_citations.py --dry-run
    python convert_citations.py
    python convert_citations.py --file some_other.js
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refs_source import REFS                      # noqa: E402
from gen_references import assign_letters, cite, cite_multi, intext_label, format_entry  # noqa: E402

ORDERED = assign_letters(REFS)
BY_OLD = {r["old"]: r for r in ORDERED if r.get("old") is not None}

# one or more bracketed numbers, optionally comma-separated across brackets:
#   [4]        [9], [10]        [1, 2]        [11],[7]
GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?:\s*,\s*\[(\d+(?:\s*,\s*\d+)*)\])*")
BRACKET = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def expand(match_text):
    """'[9], [10]' -> [9, 10]"""
    nums = []
    for grp in BRACKET.findall(match_text):
        nums.extend(int(x) for x in re.split(r"\s*,\s*", grp))
    return nums


def preceded_by_author(text, start, refs):
    """
    True if the words immediately before the citation already name its author(s), which
    means the citation is NARRATIVE and only the year should be parenthesised.
    """
    before = text[max(0, start - 60):start].rstrip()
    if not before:
        return False
    families = [a[0] for r in refs for a in r["authors"][:1]]
    for fam in families:
        # 'Vidaurre and Blankertz', 'Ang et al.', 'Thompson'
        if re.search(re.escape(fam) + r"(\s+(and|et)\s+\S+)?\.?$", before):
            return True
    return False


def convert_text(text, report):
    """Return (new_text, n_changed). Appends human-readable notes to `report`."""
    out, pos, changed = [], 0, 0
    for m in GROUP.finditer(text):
        # Skip JavaScript array indexing: cw[0], children[2], foo()[1].
        # A citation bracket in prose is always preceded by whitespace or punctuation,
        # never by an identifier character or a closing bracket. Without this guard the
        # script rewrites code as if it were a citation, which is the kind of silent
        # corruption that only shows up as a build error three steps later.
        if m.start() > 0 and (text[m.start() - 1].isalnum()
                              or text[m.start() - 1] in "_)]."):
            continue
        nums = expand(m.group(0))
        refs = [BY_OLD[n] for n in nums if n in BY_OLD]
        missing = [n for n in nums if n not in BY_OLD]
        if missing:
            report.append(("FAIL", f"[{','.join(map(str, missing))}] has no entry in "
                                   f"refs_source; left unchanged", text[max(0, m.start()-50):m.end()+20]))
            continue

        narrative = preceded_by_author(text, m.start(), refs)
        if narrative and len(refs) == 1:
            new = f"({refs[0]['_year_str']})"
            kind = "NARRATIVE"
        elif len(refs) == 1:
            new = cite(refs[0])
            kind = "simple"
        else:
            new = cite_multi(refs)
            kind = "grouped"

        out.append(text[pos:m.start()])
        out.append(new)
        pos = m.end()
        changed += 1
        ctx = text[max(0, m.start() - 55):m.start()] + ">>>" + m.group(0) + "<<<"
        report.append((kind, f"{m.group(0)} -> {new}", ctx))

    out.append(text[pos:])
    return "".join(out), changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="build_bci_docx.js")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        sys.exit(f"FAIL: {path} not found (run from the repo root)")

    src = path.read_text(encoding="utf-8")

    # Replace the whole legacy `refs` array with the generated author-date list.
    refs_block = re.search(r"const refs = \[.*?\n\];", src, re.S)
    if not refs_block:
        sys.exit("FAIL: could not find the `const refs = [ ... ];` block")

    new_lines = ["const refs = ["]
    for r in ORDERED:
        if r["tier"] == "W":
            continue
        entry = format_entry(r).replace("\\", "\\\\").replace('"', '\\"')
        new_lines.append(f'  "{entry}",')
    new_lines.append("];")
    new_refs = "\n".join(new_lines)

    # Convert the text on either side of the refs block separately, so the block itself is
    # replaced wholesale rather than having its own "[1]" prefixes rewritten.
    head, tail = src[:refs_block.start()], src[refs_block.end():]
    report = []
    head_c, n_head = convert_text(head, report)
    tail_c, n_tail = convert_text(tail, report)
    new_src = head_c + new_refs + tail_c
    n = n_head + n_tail

    kinds = {}
    for k, _, _ in report:
        kinds[k] = kinds.get(k, 0) + 1

    print("=" * 78)
    print(f"CITATION CONVERSION -- {path}")
    print("=" * 78)
    for kind, what, ctx in report:
        flag = "FAIL " if kind == "FAIL" else ("REVIEW" if kind == "NARRATIVE" else "  ok  ")
        print(f"{flag} {what}")
        print(f"       ...{ctx}")
    print("-" * 78)
    print(f"{n} citations converted   " +
          "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    n_listed = sum(1 for r in ORDERED if r["tier"] != "W")
    print(f"reference list replaced: 13 numeric -> {n_listed} author-date entries")

    if any(k == "FAIL" for k, _, _ in report):
        print("\nFAILURES PRESENT. Nothing written.")
        sys.exit(1)

    if kinds.get("NARRATIVE"):
        print(f"\n{kinds['NARRATIVE']} NARRATIVE conversions are marked REVIEW above. "
              f"Read each surrounding sentence once: a narrative citation reads well as a "
              f"sentence subject and badly after a preposition. This script does not "
              f"reword sentences.")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    bak = path.with_suffix(path.suffix + ".bak")
    if bak.exists():
        sys.exit(f"FAIL: {bak} already exists. Refusing to overwrite the original backup. "
                 f"Move it aside if you really mean to re-run.")
    shutil.copy2(path, bak)
    path.write_text(new_src, encoding="utf-8")
    print(f"\nwritten: {path}   (original preserved at {bak})")
    print("Next: node build_bci_docx.js && python audit_manuscript.py")


if __name__ == "__main__":
    main()
