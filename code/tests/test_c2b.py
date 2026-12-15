"""run_extra2.py modes end to end on the synthetic corpus of test_e2e_synthetic.py, and aggregate_c2b on their output."""
import functools
import json

import numpy as np
import pandas as pd
import pytest

import attrleak.core as core
from attrleak import extra_b
from tests.test_e2e_synthetic import _fake_corpus, _fake_emb


def _patch(monkeypatch, c, embs):
    import scripts.run_revision as rv
    monkeypatch.setattr(rv, "load_corpus", lambda *a, **k: c)
    monkeypatch.setattr(rv, "load_embeddings", lambda name: embs[name].copy())


def _rows(path):
    return pd.DataFrame([json.loads(ln) for ln in open(path)])


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_per_class_matches_sklearn():
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
    rng = np.random.default_rng(0)
    classes = ["a", "b", "c", "d"]
    y = rng.choice(classes[:3], 200)                       # class "d" absent from the test rows, "c" never predicted
    p = np.where(rng.random(200) < 0.6, y, rng.choice(["a", "b", "d"], 200))
    p[p == "c"] = "a"
    r = extra_b.per_class(y, p, classes)
    assert abs(r["ba"] - balanced_accuracy_score(y, p)) < 1e-12
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=classes[:3], zero_division=0)
    assert np.allclose(r["precision"][:3], pr) and np.allclose(r["recall"][:3], rc) and np.allclose(r["f1"][:3], f1)
    assert abs(r["macro_f1"] - f1.mean()) < 1e-12 and r["k_test"] == 3
    assert np.array(r["confusion"]).sum() == 200 and r["support"][3] == 0


def test_random_gallery_and_tertiles():
    c = _fake_corpus()
    tg = np.arange(0, len(c.ids), 2)
    g0, q0 = extra_b.random_gallery(c.ids, tg, extra_b.gallery_seed(0, 0))
    g1, _ = extra_b.random_gallery(c.ids, tg, extra_b.gallery_seed(0, 1))
    assert len(np.unique(c.ids[g0])) == len(g0) == len(np.unique(c.ids[tg]))
    assert len(np.intersect1d(g0, q0)) == 0 and len(g0) + len(q0) == len(tg)
    assert not np.array_equal(g0, g1)
    lab, cuts = extra_b.def_tertile_labels(c.nfiq2, c.labels["src"], np.arange(len(c.ids)), ("q1", "q2", "q3"))
    assert np.allclose(cuts, c.qual_cuts)                  # DEF = all images reproduces the global tiers
    assert (lab == c.labels["qual"]).all()
    a = extra_b.agreement(np.array(["x", "y", "x"]), np.array(["x", "y", "y"]))
    assert a["n"] == 3 and abs(a["share_equal"] - 2 / 3) < 1e-12


def test_dup_screen_finds_planted_duplicates():
    rng = np.random.default_rng(3)
    n = 400
    ids = np.repeat(np.arange(n // 4), 4).astype(str)
    src = np.where(np.arange(n) < 200, "s1", "s2")
    f = core.l2n(rng.standard_normal((n, 32)))
    f[300] = f[10] + 1e-4 * rng.standard_normal(32)      # cross-source duplicate of another finger
    f = core.l2n(f)
    r = extra_b.dup_screen(f, ids, src, fmr=1e-3, block=64)
    s = f @ f.T
    iu = np.triu_indices(n, 1)
    imp = s[iu][(src[iu[0]] == src[iu[1]]) & (ids[iu[0]] != ids[iu[1]])]
    assert len(imp) == r["n_imp_within"]
    thr = np.sort(imp)[int(np.ceil((1 - 1e-3) * len(imp))) - 1]
    assert abs(thr - r["thr"]) < 1e-12 and abs(imp.max() - r["thr_max"]) < 1e-12
    pairs = set(zip(r["pi"].tolist(), r["pj"].tolist()))
    assert (10, 300) in pairs
    want = int(((s[iu] > thr) & (ids[iu[0]] != ids[iu[1]])).sum())
    assert len(pairs) == want
    sp = {"def": np.arange(0, n, 3), "atk": np.arange(1, n, 3), "tgt": np.arange(2, n, 3)}
    cnt = extra_b.set_pair_counts(r["pi"], r["pj"], sp)
    assert cnt["n_cross_set"] == sum(cnt["by_set_pair"].values()) <= cnt["n_pairs"]


# ----------------------------------------------------------------------------------------------------------------------
# end to end
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """All five modes for two encoders and two splits (the MLP capped at a few epochs to keep the test short)."""
    import scripts.run_extra2 as rx
    import scripts.run_revision as rv
    mp = pytest.MonkeyPatch()
    c = _fake_corpus()
    embs = {"ctrlvit": _fake_emb(c, d=300, seed=1), "vitb": _fake_emb(c, d=300, seed=2)}
    mp.setattr(rv, "load_corpus", lambda *a, **k: c)
    mp.setattr(rv, "load_embeddings", lambda name: embs[name].copy())
    mp.setattr(rx, "mlp_grouped_pred", functools.partial(rx.mlp_grouped_pred, max_epochs=4))
    out = tmp_path_factory.mktemp("x2")
    msgs = []
    for what in ("perclass", "devpairs", "randgallery", "deftertiles"):
        for enc in embs:
            for s in (0, 1):
                msgs.append(rx.run_job(what, enc, s, str(out), {"draws": 2}))
    msgs.append(rx.run_job("dupscreen", "ctrlvit", (0, 1), str(out), {"fmr": 1e-3}))
    yield out, c, msgs
    mp.undo()


def test_modes_write_records(results):
    out, c, msgs = results
    assert all("rows in" in m for m in msgs)
    pc = _rows(out / "x2_perclass_ctrlvit_s0.jsonl")
    assert len(pc) == 3 * 2 * 4 * 3 and set(pc.probe) == {"lin", "mlp", "knn"}
    assert {"split_seed", "key_seed", "data_source", "job_seconds"} <= set(pc.columns)
    for _, r in pc.iterrows():
        cm = np.array(r.confusion)
        assert cm.shape == (len(r.classes), len(r.classes)) and cm.sum() == r.n_test
        assert abs(np.trace(cm) / cm.sum() - np.average(r.recall, weights=r.support)) < 1e-9
    dp = _rows(out / "x2_devpairs_ctrlvit_s0.jsonl")
    pairs = dp[dp.kind == "devpairs"]
    cw = dp[dp.kind == "devpairs_crosswalk"].iloc[0]
    ok = pairs[pairs.skipped.isna()] if "skipped" in pairs else pairs
    assert len(pairs) == 2 * cw.n_pairs and len(ok) > 0 and ok.lin.between(0, 1).all()
    rg = _rows(out / "x2_randgallery_ctrlvit_s0.jsonl")
    assert set(rg.draw.dropna()) >= {"first", "0", "1"}
    comp = rg[rg.kind == "rg_composition"].set_index("draw")
    assert comp.loc["0", "dev_k"] > comp.loc["first", "dev_k"] or comp.loc["first", "dev_k"] > 1
    dt = _rows(out / "x2_deftertiles_ctrlvit_s0.jsonl")
    ag = dt[dt.kind == "dt_agreement"].iloc[0]
    assert 0 < ag.share_equal_all <= 1 and len(dt[dt.kind == "dt_probe"]) == 12
    ds = _rows(out / "x2_dupscreen_ctrlvit.jsonl")
    sm = ds[ds.kind == "dup_summary"].iloc[0]
    assert sm.n_max_within == 0 and sm.thr <= sm.thr_max and len(ds[ds.kind == "dup_split"]) == 4
    assert (out / "private" / "dupscreen_pairs_ctrlvit.csv").exists()
    import scripts.run_extra2 as rx
    assert "skipped" in rx.run_job("devpairs", "ctrlvit", 0, str(out))


def test_mlp_pred_matches_grouped_probe(monkeypatch):
    import scripts.run_extra2 as rx
    import scripts.run_revision as rv
    c = _fake_corpus(n_fingers=150)
    e = _fake_emb(c, d=64)
    sp = core.split_groups(c, 1000)
    y = c.labels["src"]
    tr, te = sp["atk"], sp["tgt"]
    a = rv.probe_mlp_grouped(e[tr], y[tr], c.groups[tr], e[te], y[te], 0, max_epochs=30)
    b = rx.mlp_grouped_pred(e[tr], y[tr], c.groups[tr], e[te], y[te], 0, max_epochs=30)
    assert a["ba"] == b["ba"] and a["epochs"] == b["epochs"] and len(b["pred"]) == len(te)


def test_first_gallery_reproduces_revision(results, tmp_path, monkeypatch):
    """Draw "first" of randgallery recomputes run_revision part a (same gallery, erasers, keys and probes)."""
    import scripts.run_revision as rv
    out, c, _ = results
    embs = {"ctrlvit": _fake_emb(c, d=300, seed=1)}
    _patch(monkeypatch, c, embs)
    base = {"enc": "ctrlvit", "seed": 0}
    rev = pd.DataFrame(rv.part_a("ctrlvit", 0, base))
    leak = rev[rev.kind == "leak"].set_index(["erasure", "cfg", "attr"])
    rg = _rows(out / "x2_randgallery_ctrlvit_s0.jsonl")
    mine = rg[(rg.kind == "rg_leak") & (rg.draw == "first")].set_index(["erasure", "cfg", "attr"])
    for key, r in mine.iterrows():
        for col in ("lin_gal", "lin_qry", "knn_gal", "knn_qry"):
            x, y = r[col], leak.loc[key, col]
            assert (np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-12
    u = rev[rev.kind == "utility"].set_index("cfg")
    mu = rg[(rg.kind == "rg_utility") & (rg.draw == "first") & (rg.erasure == "leace_gal")].set_index("cfg")
    for cfg in ("raw", "rp256"):
        for col in ("eer", "tar_fmr01", "rank1", "hnsw_rank1"):
            assert abs(mu.loc[cfg, col] - u.loc[cfg, col]) < 1e-9


def test_aggregate_c2b(results, tmp_path):
    from scripts.aggregate import Macros
    from scripts.aggregate_c2b import aggregate
    out, _, _ = results
    M = Macros()
    dest = tmp_path / "agg"
    (dest / "figures").mkdir(parents=True)
    aggregate(out, dest, M, strict=False)
    tex = M.tex()
    assert all(k.startswith("xb") for k in M.d)
    for k in ("xbuvrawlin", "xbdupthr", "xbdtkappamin", "xbrgdevnmax", "xbpcheadline"):
        assert any(name.startswith(k) for name in M.d), k
    assert "\\newcommand{\\Rxb" in tex
    for f in ("tab_s_perclass_rows.tex", "tab_devpairs_rows.tex", "tab_s_randgallery_rows.tex",
              "tab_s_deftertiles_rows.tex"):
        txt = (dest / "generated" / f).read_text()
        assert "\\\\" in txt and "nan" not in txt.lower()
    assert (dest / "figures" / "fig_confusion_ctrlvit.pdf").stat().st_size > 1000
    assert any((dest / "generated" / "supplement").glob("*.csv"))
