"""Every "Table/Figure/Section S<n>" cited in a text must exist in the Supplementary Material (from its .aux)."""
from scripts.check_supplement_refs import check_refs, defined_items

AUX = "\n".join(
    [rf"\newlabel{{sec:s-{i}}}{{{{S{i}}}{{{i}}}{{Sec {i}}}{{section.{i}}}{{}}}}" for i in range(1, 10)]
    + [r"\newlabel{tab:s-a}{{S1}{2}{Cap}{table.caption.1}{}}",
       r"\newlabel{tab:s-b}{{S2}{3}{Cap}{table.caption.2}{}}"])


def test_defined_items_reads_type_from_anchor():
    d = defined_items(AUX)
    assert "Section S9" in d and "Table S2" in d
    assert "Table S3" not in d and "Figure S1" not in d


def test_check_refs_reports_missing_items_once_in_order():
    main = "See Section S3 and Section~S10; Table S2, Table S7 and again Section S10; Figure S1."
    assert check_refs(main, AUX) == ["Section S10", "Table S7", "Figure S1"]


def test_check_refs_handles_ranges_and_plurals():
    main = r"Tables S1 to S2 and Tables~S1--S5; Sections S8 and S9."
    assert check_refs(main, AUX) == ["Table S3", "Table S4", "Table S5"]
