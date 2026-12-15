"""Flatten the manuscript into one .tex file for IJISS (inline \\input files, number macros and generated table rows)
and assemble the upload folder next to it.

Usage: python scripts/flatten_tex.py ../manuscript/main.tex ../manuscript/submission/ijiss_main.tex
Macros \\R<name> from generated/numbers.tex are replaced by their values, so the submitted file has no macro layer.
The IJISS template asks for ijiss_main.tex, ijiss.cls, orcidlogo.pdf, references.bib and the figures in one folder,
so figure paths are flattened and the figures, class, logo and a comment-free copy of the bibliography are copied.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path


# SHA-256 of a project name that must not appear in the manuscript (stored as a hash so that the name itself
# does not appear in this repository). Every 5-letter window of every lower-case token is checked.
_FORBIDDEN_SHA256 = "06ad85bccd1d16993be8e17e0bd13e97763955a26b49996f62bde8bd7706b072"


def forbidden_term_present(text: str) -> bool:
    import hashlib
    for tok in set(re.findall(r"[a-z0-9]+", text.lower())):
        for i in range(len(tok) - 4):
            if hashlib.sha256(tok[i:i + 5].encode()).hexdigest() == _FORBIDDEN_SHA256:
                return True
    return False


def strip_bib_comments(text: str) -> str:
    """Drop comment lines between entries (working notes on verification) and collapse runs of blank lines."""
    out, depth = [], 0
    for line in text.splitlines():
        if depth == 0 and line.lstrip().startswith("%"):
            continue
        depth += line.count("{") - line.count("}")
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def supplement_labels(aux: str) -> dict:
    """Label -> number from a hyperref .aux file (\\newlabel{key}{{number}{page}...})."""
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))


def resolve_suprefs(text: str, labels: dict) -> str:
    """Replace \\supref{key} (a reference into the Supplementary Material) by its number."""
    missing = set()

    def rep(m):
        if m.group(1) not in labels:
            missing.add(m.group(1))
            return m.group(0)
        return labels[m.group(1)]
    text = re.sub(r"\\supref\{([^}]+)\}", rep, text)
    if missing:
        raise SystemExit(f"undefined supplement labels: {sorted(missing)}")
    return text


def strip_xr_preamble(text: str) -> str:
    """Drop the xr-hyper set-up, which the flattened file does not need once \\supref is resolved."""
    for pat in (r"% references to the Supplementary Material[^\n]*\n", r"\\usepackage\{xr-hyper\}\n",
                r"\\externaldocument\[S-\]\{supplement/supplement\}\n",
                r"\\newcommand\{\\supref\}\[1\]\{\\ref\*\{S-#1\}\}\n"):
        text = re.sub(pat, "", text, count=1)
    return text


def assemble(text: str, root: Path, dst: Path) -> str:
    """Copy class, logo, bibliography and figures into the folder of `dst`; return text with flat figure paths."""
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", text)
    text = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)figures/", r"\1", text)
    for name in figs:
        f = root / "figures" / (name if name.endswith(".pdf") else name + ".pdf")
        shutil.copy2(f, dst.parent / f.name)
    for name in ("ijiss.cls", "orcidlogo.pdf"):
        shutil.copy2(root / name, dst.parent / name)
    bib = strip_bib_comments((root / "references.bib").read_text())
    if forbidden_term_present(bib):
        raise SystemExit("forbidden term found in bibliography")
    (dst.parent / "references.bib").write_text(bib)
    return text


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    root = src.parent
    macros = {}
    for line in (root / "generated" / "numbers.tex").read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(R[a-zA-Z]+)\}\{(.*)\}$", line)
        if m:
            macros[m.group(1)] = m.group(2)

    def inline(text: str) -> str:
        def rep_input(m):
            name = m.group(1)
            if name == "generated/numbers":
                return ""
            p = root / (name if name.endswith(".tex") else name + ".tex")
            return inline(p.read_text()).rstrip()   # no trailing blank line: it would become a \\par
        text = re.sub(r"\\input\{([^}]+)\}", rep_input, text)
        text = re.sub(r"\\csname @@input\\endcsname (\S+)\s", lambda m: (root / m.group(1)).read_text().rstrip() + "\n", text)
        return text

    text = inline(src.read_text())
    # expand the table wrapper macros defined in tables_results.tex
    defs = dict(re.findall(r"\\newcommand\{\\(Tab[A-Za-z]+)\}\{%\n(.*?\n)\}\n", text, flags=re.S))
    for name, body in defs.items():
        text = text.replace(f"\\newcommand{{\\{name}}}{{%\n{body}}}\n", "")
        text = re.sub(rf"\\{name}(?![A-Za-z])", lambda _m, b=body: b, text)
    missing = set()

    def rep_macro(m):
        k = m.group(1)
        if k not in macros:
            missing.add(k)
            return m.group(0)
        return macros[k]
    text = re.sub(r"\\(R[a-z]+)(?![a-zA-Z])(\{\})?", lambda m: rep_macro(m), text)
    text = re.sub(r"%% Result tables;.*\n", "", text)
    text = strip_xr_preamble(text)   # first: its comment line mentions \\supref{...}
    aux = root / "supplement" / "supplement.aux"
    if "\\supref{" in text:
        if not aux.exists():
            raise SystemExit("build the Supplementary Material first (supplement/supplement.aux is missing)")
        text = resolve_suprefs(text, supplement_labels(aux.read_text()))
    if missing:
        raise SystemExit(f"undefined number macros: {sorted(missing)}")
    if forbidden_term_present(text):
        raise SystemExit("forbidden term found in manuscript")
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = assemble(text, root, dst)
    dst.write_text(text)
    print(f"wrote {dst} ({len(text.splitlines())} lines, {len(macros)} macros available)")


if __name__ == "__main__":
    main()
