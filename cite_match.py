"""
cite_match.py -- author-date citation matching, in ONE place.

WHY THIS EXISTS
---------------
This module is the fix for a bug I created and then reproduced. The grouped-citation
handling ("(Ramoser et al., 2000; Blankertz et al., 2008)" must be split before lookup)
was written into check_draft_citations.py and NOT into audit_manuscript.py, because they
each had their own copy of the regexes. The audit then reported two FAILs on citations
that were perfectly correct.

That is exactly the failure mode this project exists to detect: two near-copies of the
same logic drifting apart while both keep running and printing confident output. So the
logic lives here, and both consumers import it. There is no second copy to drift.

WHAT IT HANDLES, each learned from a real false positive
--------------------------------------------------------
  grouped        "(A et al., 2000; B and C, 2008)"      -> split on ";"
  same-author    "(Ang et al., 2008, 2012)"             -> Elsevier shorthand, split on ","
  multi-word     "Marissens Cueva et al. (2025)"        -> the surname is two words, so a
                 "Lopes da Silva"                          pattern anchored at any capital
                                                           matched the TAIL as its own
                                                           citation and reported it missing
  sentence-start "Recently Duan et al. (2026)"          -> the greedy surname swallows the
                                                           leading capital; retry after
                                                           dropping leading words
"""
import re

_W = r"[A-Z][\w'’\-À-ɏ]*"                       # one capitalised word
_SUR = _W + r"(?:\s+" + _W + r")*"              # "Lopes da Silva", "Marissens Cueva"
_N = _SUR + r"(?:\s+(?:and\s+" + _SUR + r"|et\s+al\.?))?"
_YR = r"(?:19|20)\d{2}[a-z]?"

NARR = re.compile(_N + r"(?:'s|’s)?\s+\(" + _YR + r"\)")
PAREN = re.compile(r"\(" + _N + r",\s*" + _YR + r"(?:,\s*" + _YR + r")*"
                   r"(?:;\s*" + _N + r",\s*" + _YR + r"(?:,\s*" + _YR + r")*)*\)")


def find_all(text):
    """Every citation-looking span, in document order, as (string, start_offset)."""
    out = [(m.group(0), m.start()) for m in NARR.finditer(text)]
    out += [(m.group(0), m.start()) for m in PAREN.finditer(text)]
    out.sort(key=lambda x: x[1])
    return out


def atoms(s):
    """
    Split a citation into the individual references it contains.
      "(A et al., 2000; B and C, 2008)"  -> ["(A et al., 2000)", "(B and C, 2008)"]
      "(Ang et al., 2008, 2012)"         -> ["(Ang et al., 2008)", "(Ang et al., 2012)"]
      "Smith and Little (2018)"          -> ["Smith and Little (2018)"]
    """
    s = s.replace("'s", "").replace("’s", "")
    if not (s.startswith("(") and s.endswith(")")):
        return [s]
    out = []
    for part in s[1:-1].split(";"):
        part = part.strip()
        m = re.match(r"^(.*?),\s*(" + _YR + r"(?:\s*,\s*" + _YR + r")*)$", part)
        if not m:
            out.append(f"({part})")
            continue
        label, years = m.group(1).strip(), m.group(2)
        for y in re.split(r"\s*,\s*", years):
            out.append(f"({label}, {y})")
    return out


def resolves(s, known):
    """
    True if EVERY reference inside `s` is in `known` (a set/dict of the exact in-text
    strings the bibliography generates, both parenthetical and narrative forms).
    """
    for atom in atoms(s):
        if atom in known:
            continue
        body = atom[1:-1] if atom.startswith("(") else atom
        words = body.split()
        hit = False
        for i in range(1, len(words)):
            cand = " ".join(words[i:])
            cand = f"({cand})" if atom.startswith("(") else cand
            if cand in known:
                hit = True
                break
        if not hit:
            return False
    return True


def unresolved(text, known):
    """Every distinct citation span in `text` that does not fully resolve."""
    bad, seen = [], set()
    for s, pos in find_all(text):
        if resolves(s, known) or s in seen:
            continue
        seen.add(s)
        bad.append((text.count("\n", 0, pos) + 1, s))
    return bad


def strip(text):
    """Remove citations, so a citation year is never read as a datum."""
    return NARR.sub(" ", PAREN.sub(" ", text))
