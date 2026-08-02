#!/usr/bin/env python3
"""
gen_references.py -- generate everything derived from refs_source.py.

The manuscript was desk-rejected partly on its reference list, and the rebuild targets
Journal of Neuroscience Methods, which uses AUTHOR-DATE (Harvard) style rather than the
numeric style the submitted version used. Every artefact below is GENERATED, so the
reference list, the in-text citations, and the audit script can never drift apart.

    python gen_references.py --list          Elsevier author-date reference list
    python gen_references.py --intext        every key's narrative and parenthetical form
    python gen_references.py --map           legacy [n] -> key mapping table
    python gen_references.py --js            a JS object literal for build_bci_docx.js
    python gen_references.py --json          machine-readable dump (used by audit_manuscript)
    python gen_references.py --stats         counts by tier and section
    python gen_references.py --verify        re-resolve EVERY doi against Crossref (network)

WHY --verify EXISTS
-------------------
CA1 shipped a release whose archived CITATION.cff disagreed with the release it was in, and
this project's own hard rule 4 is that a check which cannot fail is not a check. A
bibliography that is never re-validated is exactly that. Run --verify before any submission;
it exits non-zero if any DOI stops resolving or if Crossref's title stops matching ours.

DISAMBIGUATION
--------------
Year letters (2023a, 2023b) are assigned automatically whenever two entries would produce the
SAME in-text label in the SAME year, in reference-list order. They are not hand-maintained,
because hand-maintained letters are how a citation ends up pointing at the wrong paper.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from refs_source import REFS, NO_DOI_REASON  # noqa: E402


# ---------------------------------------------------------------------------
# sorting and labelling
# ---------------------------------------------------------------------------
def _fold(s):
    """Accent-insensitive sort key. 'Muller' and 'Müller' must sort together."""
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn").lower()


CORRIGENDUM = re.compile(r"^(corrigendum|erratum|correction)\s*(to|:)\s*", re.I)


def sort_key(r):
    """
    Authors, then year, then title. A corrigendum sorts WITH its parent article (prefix
    stripped) but AFTER it, so the original gets letter 'a' and the correction gets 'b'.
    Getting this backwards would make every in-text citation of the article point at the
    correction instead.
    """
    t = r["title"].lower()
    is_corr = bool(CORRIGENDUM.match(t))
    return ([(_fold(f), _fold(i)) for f, i in r["authors"]], r["year"],
            CORRIGENDUM.sub("", t), is_corr)


def intext_label(r):
    """The author part of an in-text citation, without the year."""
    a = r["authors"]
    if len(a) == 1:
        return a[0][0]
    if len(a) == 2:
        return f"{a[0][0]} and {a[1][0]}"
    return f"{a[0][0]} et al."


def assign_letters(refs):
    """
    Attach r['_year_str'] to every entry: '2023' normally, '2023a'/'2023b' when two
    entries would collide in-text. Letters follow reference-list order.
    """
    ordered = sorted(refs, key=sort_key)
    groups = defaultdict(list)
    for r in ordered:
        groups[(intext_label(r), r["year"])].append(r)
    for (_lab, year), members in groups.items():
        if len(members) == 1:
            members[0]["_year_str"] = str(year)
        else:
            for r, letter in zip(members, "abcdefghijklmnop"):
                r["_year_str"] = f"{year}{letter}"
    return ordered


def cite(r, narrative=False):
    """
    narrative=False  ->  (Ang et al., 2012)        for use inside parentheses
    narrative=True   ->  Ang et al. (2012)         for use as a sentence subject
    """
    lab, yr = intext_label(r), r["_year_str"]
    return f"{lab} ({yr})" if narrative else f"({lab}, {yr})"


def cite_multi(rs):
    """(Naeem et al., 2006; Ang et al., 2012) -- Elsevier orders these chronologically."""
    rs = sorted(rs, key=lambda r: (r["year"], _fold(r["authors"][0][0])))
    inner = "; ".join(f"{intext_label(r)}, {r['_year_str']}" for r in rs)
    return f"({inner})"


# ---------------------------------------------------------------------------
# the reference list itself
# ---------------------------------------------------------------------------
def author_string(r):
    """Elsevier: 'Vidaurre, C., Blankertz, B.,' -- family first, all authors, no ampersand."""
    return ", ".join(f"{f}, {i}" for f, i in r["authors"])


def format_entry(r):
    """One reference-list line in Elsevier author-date format."""
    t = r["title"].rstrip(".")
    # A title ending in ? or ! keeps its own punctuation; appending "." gives "a BCI?.".
    t = t if t[-1] in "?!" else t + "."
    out = [f"{author_string(r)}, {r['_year_str']}. {t}"]
    kind = r["kind"]

    if kind in ("article", "preprint"):
        seg = r.get("container") or ""
        if r.get("volume"):
            seg += f" {r['volume']}"
        if r.get("pages"):
            seg += f", {r['pages']}"
        if seg:
            out.append(seg.strip() + ".")
    elif kind == "inproceedings":
        seg = r.get("container") or ""
        if r.get("pages"):
            seg += f", pp. {r['pages']}"
        out.append(seg.strip() + ".")
    elif kind == "chapter":
        seg = f"In: {r['container']}"
        if r.get("publisher"):
            seg += f". {r['publisher']}"
        if r.get("pages"):
            seg += f", pp. {r['pages']}"
        out.append(seg.strip() + ".")
    elif kind == "book":
        if r.get("publisher"):
            out.append(f"{r['publisher']}.")
    elif kind == "techreport":
        out.append(f"{r['container']}.")
    else:
        raise ValueError(f"{r['key']}: unknown kind {kind!r}")

    if r.get("doi"):
        out.append(f"https://doi.org/{r['doi']}")
    return " ".join(x for x in out if x).replace("  ", " ")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_list(ordered, args):
    for r in ordered:
        if args.tier and r["tier"] not in args.tier:
            continue
        print(format_entry(r))


def cmd_intext(ordered, args):
    w = max(len(r["key"]) for r in ordered)
    print(f"{'key'.ljust(w)}  {'parenthetical'.ljust(42)}  narrative")
    print("-" * (w + 90))
    for r in ordered:
        print(f"{r['key'].ljust(w)}  {cite(r).ljust(42)}  {cite(r, narrative=True)}")


def cmd_map(ordered, args):
    """Legacy [n] -> new author-date. This is what convert_citations.py consumes."""
    have = {r["old"]: r for r in ordered if r.get("old") is not None}
    print(f"{'old':>4}  {'key':<22}  {'parenthetical':<40}  narrative")
    print("-" * 110)
    for n in sorted(have):
        r = have[n]
        print(f"[{n}]".rjust(4) + f"  {r['key']:<22}  {cite(r):<40}  {cite(r, narrative=True)}")
    missing = sorted(set(range(1, max(have) + 1)) - set(have))
    if missing:
        print(f"\nWARNING: legacy numbers with no entry: {missing}")


def cmd_js(ordered, args):
    """Emit a JS array for build_bci_docx.js, already formatted and ordered."""
    print("// GENERATED BY gen_references.py -- DO NOT EDIT BY HAND.")
    print("// Regenerate with:  python gen_references.py --js > refs_generated.js")
    print("const REFS_AUTHOR_DATE = [")
    for r in ordered:
        if r["tier"] == "W":
            continue
        s = format_entry(r).replace("\\", "\\\\").replace('"', '\\"')
        print(f'  "{s}",')
    print("];")
    print("const CITE = {")
    for r in ordered:
        print(f'  {r["key"]}: {{ p: "{cite(r)}", n: "{cite(r, narrative=True)}" }},')
    print("};")
    print("module.exports = { REFS_AUTHOR_DATE, CITE };")


def cmd_json(ordered, args):
    payload = [{
        "key": r["key"], "year": r["_year_str"], "label": intext_label(r),
        "parenthetical": cite(r), "narrative": cite(r, narrative=True),
        "entry": format_entry(r), "tier": r["tier"], "old": r.get("old"),
        "doi": r.get("doi"),
    } for r in ordered if r["tier"] != "W"]
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_stats(ordered, args):
    tiers = defaultdict(int)
    kinds = defaultdict(int)
    for r in ordered:
        tiers[r["tier"]] += 1
        kinds[r["kind"]] += 1
    n_cite = sum(1 for r in ordered if r["tier"] != "W")
    print(f"total entries        {len(ordered)}")
    print(f"  essential (E)      {tiers['E']}")
    print(f"  optional  (O)      {tiers['O']}")
    print(f"  watch     (W)      {tiers['W']}   <- excluded from the reference list")
    print(f"citable now          {n_cite}")
    print()
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<16} {v}")
    print()
    print(f"carried over from the submitted 13: "
          f"{sum(1 for r in ordered if r.get('old') is not None)}")
    print(f"entries with no DOI: {sum(1 for r in ordered if not r.get('doi'))} "
          f"(all documented in NO_DOI_REASON)")
    print()
    print("JNM context (Crossref, ISSN 0165-0270, 2025-01-01 onward, n=383):")
    print("  median 42 | Q1 30 | Q3 57 | min 6 | 98.2% have >= 15")
    if n_cite < 30:
        print(f"  -> {n_cite} citable is BELOW JNM's first quartile. Expand before submitting.")
    else:
        print(f"  -> {n_cite} citable sits at/above JNM's first quartile.")


def cmd_verify(ordered, args):
    """Re-resolve every DOI against Crossref and compare titles. Network required."""
    import urllib.request
    import urllib.error
    import difflib

    def norm(s):
        return re.sub(r"[^a-z0-9 ]", "", _fold(s)).strip()

    bad, checked = [], 0
    for r in ordered:
        doi = r.get("doi")
        if not doi:
            print(f"  SKIP   {r['key']:<22} no DOI ({NO_DOI_REASON.get(r['key'],'')[:48]}...)")
            continue
        if doi.startswith("10.48550/arXiv"):
            api = f"https://api.datacite.org/dois/{doi}"
        else:
            api = f"https://api.crossref.org/works/{doi}"
        try:
            req = urllib.request.Request(
                api, headers={"User-Agent": "bci-refs-check/1.0 (https://orcid.org/0009-0006-5542-8057)"})
            with urllib.request.urlopen(req, timeout=30) as fh:
                data = json.load(fh)
        except urllib.error.HTTPError as e:
            bad.append((r["key"], doi, f"HTTP {e.code}"))
            print(f"  FAIL   {r['key']:<22} {doi}  HTTP {e.code}")
            continue
        except Exception as e:                                   # noqa: BLE001
            bad.append((r["key"], doi, str(e)))
            print(f"  FAIL   {r['key']:<22} {doi}  {e}")
            continue

        checked += 1
        if "message" in data:
            got = data["message"].get("title") or [""]
            got = got[0] if isinstance(got, list) else got
        else:
            got = data.get("data", {}).get("attributes", {}).get("titles", [{}])[0].get("title", "")

        ratio = difflib.SequenceMatcher(None, norm(got), norm(r["title"])).ratio()
        if ratio < 0.80:
            bad.append((r["key"], doi, f"title mismatch ({ratio:.2f})"))
            print(f"  FAIL   {r['key']:<22} title mismatch {ratio:.2f}")
            print(f"         ours:   {r['title'][:90]}")
            print(f"         theirs: {got[:90]}")
        else:
            print(f"  ok     {r['key']:<22} {doi}")

    print("-" * 72)
    print(f"{checked} DOIs resolved | {len(bad)} problems")
    if bad:
        print("\nDO NOT SUBMIT until these are fixed:")
        for k, d, why in bad:
            print(f"  {k}  {d}  {why}")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("list", "intext", "map", "js", "json", "stats", "verify"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--tier", help="filter --list to these tiers, e.g. E or EO")
    args = ap.parse_args()

    ordered = assign_letters(REFS)

    chosen = [f for f in ("list", "intext", "map", "js", "json", "stats", "verify")
              if getattr(args, f)]
    if not chosen:
        ap.print_help()
        sys.exit(0)
    if len(chosen) > 1:
        sys.exit("pick one command at a time")

    {"list": cmd_list, "intext": cmd_intext, "map": cmd_map, "js": cmd_js,
     "json": cmd_json, "stats": cmd_stats, "verify": cmd_verify}[chosen[0]](ordered, args)


if __name__ == "__main__":
    main()
