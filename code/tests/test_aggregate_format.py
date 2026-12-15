"""Formatting helpers of the aggregation (no data needed)."""
from scripts.aggregate import ENC_ORDER, fmt_msd


def test_fmt_msd_rounds_and_formats():
    assert fmt_msd(55.44, 2.06) == "55.4\\,{\\scriptsize$\\pm$2.1}"
    assert fmt_msd(0.354, 0.021, nd=2) == "0.35\\,{\\scriptsize$\\pm$0.02}"


def test_tables_list_ctrlvit_first():
    assert ENC_ORDER[0] == "ctrlvit" and sorted(ENC_ORDER) == sorted(["vitb", "vitl", "fingervit", "deepprint",
                                                                      "ctrlvit"])


def test_person_counts_from_corpus_stats():
    import json
    from pathlib import Path
    from scripts.aggregate import person_counts
    stats = json.loads((Path(__file__).resolve().parents[2] / "results" / "corpus_stats.json").read_text())
    assert person_counts(stats) == (713, 376, 1089)


def test_partition_summary_mean_min_max():
    import pandas as pd
    from scripts.aggregate import partition_summary
    df = pd.DataFrame({"seed": [0, 0, 1, 1], "set": ["def", "def", "def", "def"], "source": ["a", "b", "a", "b"],
                       "units": [2, 3, 4, 3], "fingers": [5, 5, 6, 6], "images": [10, 20, 12, 22]})
    s = partition_summary(df)
    assert s.loc["def", "units"] == (6.0, 5, 7)
    assert s.loc["def", "images"] == (32.0, 30, 34)
