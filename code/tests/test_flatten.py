"""Supplement references in the flattened upload source."""
import pytest

from scripts.flatten_tex import resolve_suprefs, strip_xr_preamble, supplement_labels

AUX = r"""\relax
\newlabel{tab:s-erasure-src}{{S5}{4}{SRC after erasure}{table.caption.5}{}}
\newlabel{sec:s-robust}{{S6}{7}{Robustness checks}{section.6}{}}
"""


def test_supplement_labels_parses_hyperref_aux():
    assert supplement_labels(AUX) == {"tab:s-erasure-src": "S5", "sec:s-robust": "S6"}


def test_resolve_suprefs_replaces_and_rejects_unknown():
    lab = supplement_labels(AUX)
    assert resolve_suprefs(r"Table~\supref{tab:s-erasure-src}, Section~\supref{sec:s-robust}.", lab) == \
        "Table~S5, Section~S6."
    with pytest.raises(SystemExit):
        resolve_suprefs(r"\supref{tab:nope}", lab)


def test_strip_xr_preamble_removes_only_the_xr_lines():
    pre = ("% references to the Supplementary Material (flatten_tex.py replaces \\supref{...} by the number from "
           "its .aux)\n\\usepackage{xr-hyper}\n\\usepackage[hypertexnames=false]{hyperref}\n"
           "\\externaldocument[S-]{supplement/supplement}\n\\newcommand{\\supref}[1]{\\ref*{S-#1}}\n\\begin{document}\n")
    assert strip_xr_preamble(pre) == "\\usepackage[hypertexnames=false]{hyperref}\n\\begin{document}\n"
