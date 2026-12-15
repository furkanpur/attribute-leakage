"""Design-choice ablation summary (scripts/aggregate_ablation.py): paired comparison, above-chance flips, missing
inputs (no real data)."""
import json

import pandas as pd

from scripts import aggregate_ablation as ab
from scripts.aggregate import Macros


def _grid_rows(enc, seed, shift=0.0):
    rows = []
    for era, cfg in ab.STATES:
        for a, base in (("src", 0.50), ("dev", 0.11), ("imp", 0.60), ("qual", 0.34)):
            rows.append({"kind": "attack", "enc": enc, "seed": seed, "erasure": era, "cfg": cfg, "attr": a,
                         "lin_ba": base + shift + 0.001 * seed, "knn_ba": base + shift - 0.001 * seed})
    return rows


def _write(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_compare_change_and_flip():
    ref = pd.DataFrame({"enc": "e", "attr": "src", "erasure": "none", "cfg": "raw", "probe": "lin",
                        "seed": [0, 1, 2], "ba": [11.0, 11.2, 11.1]})
    alt = ref.assign(ba=[20.0, 21.0, 22.0])
    d = ab.compare(ref, alt)
    assert len(d) == 1
    assert abs(d.change.iloc[0] - (21.0 - 11.1)) < 1e-9
    assert not d.above_ref.iloc[0] and d.above_alt.iloc[0]          # chance 11.1 for the source


def test_aggregate_dp_splits_and_missing(tmp_path):
    grid, dporig = tmp_path / "grid", tmp_path / "dporig"
    for s in range(5):
        _write(grid, f"grid_deepprint_s{s}.jsonl", _grid_rows("deepprint", s, shift=0.05))
        _write(grid, f"grid_vitb_s{s}.jsonl", _grid_rows("vitb", s))
        _write(dporig, f"grid_deepprintorig_s{s}.jsonl", _grid_rows("deepprintorig", s))
    M = Macros()
    res = ab.aggregate(M, tmp_path, grid=grid, dporig=dporig)
    assert M.d["abldpcells"] == str(4 * len(ab.STATES) * len(ab.PROBES))
    assert M.d["abldpmean"] == "$-$5.0"                                 # first minus selected chain, points
    assert M.d["abldporigsrcmax"] == "50.2" and M.d["abldpselsrcmax"] == "55.2"   # first chain, selected chain
    assert int(M.d["ablsplitscells"]) == 2 * 4 * len(ab.STATES) * len(ab.PROBES)
    for f in ("geopad", "geocrop", "noweight", "balsub", "hyper", "gallery", "nfiq"):
        assert M.d[f"abl{f}cells"] == "--" and M.d[f"abl{f}flips"] == "--"
    assert set(res["dp"].enc) == {"deepprint"}
    assert (tmp_path / "generated" / "supplement" / "ablation_cells.csv").exists()
