"""Check that every "Table S<n>", "Figure S<n>" or "Section S<n>" cited in a text exists in the Supplementary Material.

The master manuscript cites the supplement through \\supref (xr-hyper), which LaTeX itself checks. This script covers
texts in which the numbers are plain strings: the flattened upload (flatten_tex.py resolves \\supref to numbers) and the
response letter. The defined items come from the supplement's .aux, where hyperref's anchor names the kind of item
(section.N, table.caption.N, figure.caption.N).

Usage: python -m scripts.check_supplement_refs --aux manuscript/supplement/supplement.aux FILE [FILE ...]
Exits 1 and lists the missing items when any cited item is not defined.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

KINDS = {"section": "Section", "subsection": "Section", "table": "Table", "figure": "Figure"}
_LABEL = re.compile(r"\\newlabel\{[^}]+\}\{\{(S\d+)\}\{[^}]*\}\{.*?\}\{([a-z]+)\.[^}]*\}")
_CITE = re.compile(r"\b(Table|Figure|Section)(s?)(?:~|\s)+S(\d+)"
                   r"(?:\s*(to|--|\u2013|and)\s*(?:~|\s)*S?(\d+))?")


def defined_items(aux: str) -> set[str]:
    """{"Table S1", "Section S3", ...} from the \\newlabel lines of a hyperref .aux file."""
    out = set()
    for num, anchor in _LABEL.findall(aux):
        kind = KINDS.get(anchor)
        if kind:
            out.add(f"{kind} {num}")
    return out


def cited_items(text: str) -> list[str]:
    """Cited supplement items in order of first appearance; plural ranges ("Tables S1 to S4") are expanded."""
    seen: list[str] = []
    for kind, plural, first, conn, last in _CITE.findall(text):
        nums = [int(first)]
        if plural and last:
            nums = list(range(int(first), int(last) + 1)) if conn != "and" else [int(first), int(last)]
        for n in nums:
            item = f"{kind} S{n}"
            if item not in seen:
                seen.append(item)
    return seen


def check_refs(main_tex: str, sup_aux: str) -> list[str]:
    """Items cited in main_tex that the supplement (its .aux content) does not define, in order of appearance."""
    have = defined_items(sup_aux)
    return [c for c in cited_items(main_tex) if c not in have]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--aux", required=True, help="supplement .aux file")
    ap.add_argument("files", nargs="+", help="texts to check")
    a = ap.parse_args()
    aux = Path(a.aux).read_text(encoding="utf-8")
    bad = False
    for f in a.files:
        missing = check_refs(Path(f).read_text(encoding="utf-8"), aux)
        if missing:
            bad = True
            print(f"{f}: not in the supplement: {', '.join(missing)}")
        else:
            print(f"{f}: ok ({len(cited_items(Path(f).read_text(encoding='utf-8')))} supplement items cited)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
