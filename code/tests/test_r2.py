"""Round-2 checks (scripts/r2_extra.py) end to end on the synthetic corpus (no real data)."""
import json

import numpy as np
import pytest

from attrleak.core import ATTRS
from tests.test_e2e_synthetic import _fake_corpus, _fake_emb


def _read(path):
    return [json.loads(line) for line in open(path)]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    import scripts.r2_extra as r2
    import scripts.run_imbalance_hyper as rih
    out = tmp_path_factory.mktemp("r2")
    c = _fake_corpus()
    e = _fake_emb(c)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rih, "load_corpus", lambda *a, **k: c)
        mp.setattr(rih, "load_embeddings", lambda name: e.copy())
        mp.setattr(r2, "load_embeddings", lambda name: e.copy())
        r2._SCREEN.clear()
        msgs = [r2.run_job(w, "ctrlvit", 0, str(out)) for w in ("fitsize", "inlpbal", "dupsens")]
        again = r2.run_job("fitsize", "ctrlvit", 0, str(out))
    assert all("rows in" in m for m in msgs), msgs
    assert "skipped" in again
    return out, c


def test_fitsize(results):
    out, c = results
    rows = _read(out / "fs_ctrlvit_s0.jsonl")
    fits = {r["fit"]: r for r in rows if r["kind"] == "fs_fit"}
    assert set(fits) == {"def", "def50", "def25", "def10", "defrand", "defsub"}
    n = {k: v["n_fit"] for k, v in fits.items()}
    assert n["def"] > n["def50"] > n["def25"] > n["def10"] > 0
    assert fits["def"]["frac_def"] == 1.0
    for v in fits.values():                          # identity utility of the erased templates
        assert 0.0 <= v["eer"] <= 0.5 and 0.0 <= v["tar_fmr01"] <= 1.0 and 0.0 <= v["rank1"] <= 1.0
    # the size control has about as many images as the balanced subset (whole units: overshoot below one unit)
    unit_max = int(np.max(np.unique(c.groups, return_counts=True)[1]))
    assert abs(n["defrand"] - n["defsub"]) <= unit_max
    probes = [r for r in rows if r["kind"] == "fs_probe"]
    assert len(probes) == len(fits) * len(ATTRS)
    for r in probes:
        assert r["key_seed"] == 7_000_000 + 2       # split 0, rp256
        for p in ("lin", "knn", "mlp"):
            assert 0.0 <= r[p] <= 1.0


def test_inlpbal(results):
    out, _ = results
    rows = _read(out / "ib_ctrlvit_s0.jsonl")
    assert {(r["fit"], r["iters"]) for r in rows} == {("def", 8), ("def", 32), ("def_sub", 8), ("def_sub", 32)}
    assert all(r["kind"] == "imb_inlp" and r["attr"] == "src" for r in rows)


def test_dupsens(results):
    out, _ = results
    rows = _read(out / "ds_ctrlvit_s0.jsonl")
    sp = [r for r in rows if r["kind"] == "ds_split"]
    assert len(sp) == 1 and sp[0]["n_tgt_dropped"] >= 0
    probes = [r for r in rows if r["kind"] == "ds_probe"]
    assert len(probes) == 2 * 3 * len(ATTRS)
    by = {(r["variant"], r["cfg"], r["attr"]): r for r in probes}
    for cfg in ("raw", "rp256"):
        for a in ATTRS:
            assert by[("excl_tgt", cfg, a)]["n_test"] <= by[("none", cfg, a)]["n_test"]
            assert by[("excl_both", cfg, a)]["n_train"] <= by[("none", cfg, a)]["n_train"]
        assert "rec_knn" in by[("none", cfg, "src")]
    if sp[0]["n_tgt_dropped"] == 0:      # nothing to drop: the variants reproduce the standard probe
        assert by[("excl_tgt", "raw", "src")]["lin"] == by[("none", "raw", "src")]["lin"]


def test_aggregate_r2(results, tmp_path):
    """scripts/aggregate_r2.py on the synthetic records: reduction arithmetic, reproduction check, table rows."""
    import pandas as pd

    from scripts import aggregate_r2 as agg
    from scripts.aggregate import CHANCE, Macros
    out, _ = results
    fs = pd.DataFrame(_read(out / "fs_ctrlvit_s0.jsonl"))
    full = fs[(fs.kind == "fs_probe") & (fs.fit == "def")]
    ref = []
    for _, r in full.iterrows():
        for p in ("lin", "mlp", "knn"):
            k = CHANCE[r.attr]
            ref.append({"enc": "ctrlvit", "seed": 0, "erasure": "none", "cfg": "rp256", "attr": r.attr, "probe": p,
                        "ba": 100 * (k + 0.5 * (1 - k))})                 # unerased: L = 0.5
            ref.append({"enc": "ctrlvit", "seed": 0, "erasure": "leace", "cfg": "rp256", "attr": r.attr, "probe": p,
                        "ba": 100 * r[p]})                                # the grid's DEF fit = the 'def' fit
    fit = fs[(fs.kind == "fs_fit") & (fs.fit == "def")].iloc[0]
    grid_u = pd.DataFrame([{"enc": "ctrlvit", "seed": 0, "kind": "utility", "erasure": "leace", "cfg": "rp256",
                            "eer": fit.eer}])
    M = Macros()
    agg.fitsize(M, fs, pd.DataFrame(ref), grid_u, tmp_path)
    assert M.d["fsreprodiff"] == "0.00" and M.d["fsfulleerchange"] == "0.0"
    exp = np.mean([100 * (1 - agg.L(100 * r.lin, r.attr) / 0.5) for _, r in full.iterrows()])
    assert M.d["fsfulllinred"] == f"{exp:.0f}" and M.d["fsfulllinredctrlvit"] == f"{exp:.0f}"
    assert M.d["fsfullfrac"] == "100"
    assert len((tmp_path / "tab_s_fitsize_rows.tex").read_text().strip().splitlines()) == len(agg.FITS)
    ds = pd.DataFrame(_read(out / "ds_ctrlvit_s0.jsonl"))
    M2 = Macros()
    agg.dupsens(M2, ds, tmp_path)
    sp = ds[ds.kind == "ds_split"].iloc[0]
    assert M2.d["dstgtdropmin"] == str(int(sp.n_tgt_dropped)) and M2.d["dstgtdroptotal"] == str(int(sp.n_tgt_dropped))
    assert (tmp_path / "tab_s_dupsens_rows.tex").read_text().startswith("ctrl-vit & ")


class _Macros:
    def __init__(self):
        self.v = {}

    def add(self, k, v, fmt="{}"):
        self.v[k] = fmt.format(v)

    def set(self, k, v):
        self.v[k] = v


def test_person_overlap(tmp_path):
    """Persons counted only in sources whose subject keys identify persons; a key spanning two units is reported."""
    import pandas as pd

    from attrleak.core import SUBJECT_SOURCES as CORE
    from scripts.aggregate import SUBJECT_SOURCES
    from scripts.aggregate_r2 import person_overlap
    assert set(SUBJECT_SOURCES) == set(CORE)
    part = pd.DataFrame({
        "path": ["a1", "a2", "b1", "c1", "f1"],
        "finger": ["casia_v5:001:L0", "casia_v5:002:L0", "casia_v5:001:R1", "sd302:9:01", "fvc2000:DB1_B:7"],
        "source": ["casia_v5", "casia_v5", "casia_ageing", "sd302", "fvc2000"],
        "unit": ["casia_v5:s:001", "casia_v5:s:002", "casia_ageing:s:0005", "sd302:s:9", "fvc2000:DB1_B:7"],
        "split0": ["def", "atk", "tgt", "def", "atk"], "split1": ["atk", "atk", "atk", "tgt", "def"]})
    train = pd.DataFrame({"path": ["t1", "t2"], "identity": ["casia_v5:001:L2", "fvc2000:DB1_B:9"],
                          "source": ["casia_v5", "fvc2000"], "role": ["train", "val"]})
    part.to_csv(tmp_path / "p.csv", index=False)
    train.to_csv(tmp_path / "t.csv", index=False)
    m = _Macros()
    person_overlap(m, tmp_path / "p.csv", tmp_path / "t.csv")
    assert m.v["ovpersons"] == "3"            # casia_v5:001, casia_v5:002, sd302:9; the FVC database key is not a person
    assert m.v["ovpersonsshared"] == "1"
    assert m.v["xlinkpersons"] == "1" and m.v["xlinkpersonsword"] == "one"
    assert (m.v["xlinkapart"], m.v["xlinkcombos"]) == ("1", "2")    # different sets in split0, same set in split1
    train.loc[0, "identity"] = "casia_v5:002:L0"                    # a shared finger must stop the aggregation
    train.to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(SystemExit):
        person_overlap(m, tmp_path / "p.csv", tmp_path / "t.csv")


def test_def_support():
    """DEF rows of the attribute support are the corpus totals minus ATK and TGT, checked against the source rows."""
    import pandas as pd

    from scripts.aggregate import def_support
    stats = {"src": {"images": 10, "fingers": 5, "classes": {"x": 6, "y": 4}},
             "dev": {"images": 4, "fingers": 2, "classes": {"C": 2, "E": 2}},
             "imp": {"images": 4, "fingers": 2, "classes": {"roll": 4}},
             "qual": {"images": 6, "fingers": 3, "classes": {"q1_low": 3, "q2_mid": 3}}}
    da = pd.DataFrame([
        {"seed": 0, "set": "atk", "attr": "src", "images": 3, "fingers": 2, "n_classes": 2, "classes": "x:2;y:1"},
        {"seed": 0, "set": "tgt", "attr": "src", "images": 3, "fingers": 1, "n_classes": 1, "classes": "x:3"},
        {"seed": 0, "set": "atk", "attr": "dev", "images": 2, "fingers": 1, "n_classes": 1, "classes": "C:2"},
        {"seed": 0, "set": "tgt", "attr": "dev", "images": 1, "fingers": 0, "n_classes": 1, "classes": "E:1"},
        {"seed": 0, "set": "atk", "attr": "imp", "images": 2, "fingers": 1, "n_classes": 1, "classes": "roll:2"},
        {"seed": 0, "set": "tgt", "attr": "imp", "images": 1, "fingers": 0, "n_classes": 1, "classes": "roll:1"},
        {"seed": 0, "set": "atk", "attr": "qual", "images": 3, "fingers": 1, "n_classes": 1, "classes": "q1_low:3"},
        {"seed": 0, "set": "tgt", "attr": "qual", "images": 1, "fingers": 1, "n_classes": 1, "classes": "q2_mid:1"}])
    part = pd.DataFrame({"seed": [0, 0], "set": ["def", "def"], "source": ["x", "y"], "images": [1, 3]})
    d = def_support(da, stats, part).set_index("attr")
    assert (d.loc["src", "images"], d.loc["src", "fingers"], d.loc["src", "n_classes"]) == (4, 2, 2)
    assert (d.loc["dev", "images"], d.loc["dev", "n_classes"]) == (1, 1)              # C exhausted, one E left
    assert (d.loc["qual", "images"], d.loc["qual", "n_classes"]) == (2, 1)
    part.loc[0, "images"] = 2                                                          # source rows disagree
    with pytest.raises(SystemExit):
        def_support(da, stats, part)


def test_fitsize_regime():
    """Damage of small fits is split by the ratio of fit size to embedding dimension, per split against the full fit."""
    import pandas as pd
    from scripts.aggregate import Macros
    from scripts.aggregate_r2 import fitsize_regime
    rows = []
    for e, dim in (("ctrlvit", 768), ("deepprint", 512)):
        for seed in (0, 1):
            rows.append(dict(enc=e, seed=seed, dim=dim, fit="def", n_fit=7000, eer=0.03, tar_fmr01=0.8, rank1=0.8))
            # n close to d for ctrl-vit (damaged), far above d for DeepPrint (harmless)
            rows.append(dict(enc=e, seed=seed, dim=dim, fit="def10", n_fit=760, eer=0.03 if e == "deepprint" else 0.12,
                             tar_fmr01=0.8 if e == "deepprint" else 0.3, rank1=0.8 if e == "deepprint" else 0.4))
            # 560 images: below d for ctrl-vit (harmless), close to d for DeepPrint (damaged)
            for fit in ("defrand", "defsub"):
                rows.append(dict(enc=e, seed=seed, dim=dim, fit=fit, n_fit=560,
                                 eer=0.06 if e == "deepprint" else 0.031,
                                 tar_fmr01=0.5 if e == "deepprint" else 0.79, rank1=0.6))
    M = Macros()
    fitsize_regime(M, pd.DataFrame(rows))
    assert M.d["fsneardrelmax"] == "300"            # ctrl-vit 0.12 / 0.03 - 1
    assert M.d["fsneardtmrdropmax"] == "50"
    assert M.d["fsoffdrelmax"] == "3"               # only the harmless fits lie outside the band
    assert M.d["fsoffdtmrdropmax"] == "1.0"
    assert M.d["fstenthtmrctrlvitmin"] == "30.0" and M.d["fstenthworstnctrlvit"] == "760"
    assert M.d["fssmalleerdeepprintmax"] == "6.0" and M.d["fssmalltmrdeepprintmin"] == "50.0"
    assert M.d["fsdimdeepprint"] == "512"
