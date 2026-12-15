"""Class imbalance, tuned probes and CPU cost (scripts/run_imbalance_hyper.py, scripts/aggregate_c2a.py) end to end
on the synthetic corpus, plus the equivalences the helpers claim (no real data)."""
import json

import numpy as np
import pytest

import attrleak.core as core
from attrleak import extra_a as xa
from tests.test_e2e_synthetic import _fake_corpus, _fake_emb

SPLITS = (0, 1)


def _read(path):
    return [json.loads(line) for line in open(path)]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """All three modes for one encoder on two splits (timing: split 0), with reduced grids."""
    import scripts.run_imbalance_hyper as rih
    out = tmp_path_factory.mktemp("c2a")
    c = _fake_corpus()
    e = _fake_emb(c)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rih, "load_corpus", lambda *a, **k: c)
        mp.setattr(rih, "load_embeddings", lambda name: e.copy())
        mp.setattr(rih, "C_GRID", (0.1, 1.0))
        mp.setattr(rih, "K_GRID", (5, 15))
        mp.setattr(rih, "MLP_GRID", ((128, 1e-3), (256, 1e-3)))
        mp.setattr(rih, "REPEATS", 2)
        msgs = [rih.run_job(w, "ctrlvit", s, str(out)) for w in ("imbalance", "hyper") for s in SPLITS]
        msgs.append(rih.run_job("timing", "ctrlvit", 0, str(out)))
        again = rih.run_job("hyper", "ctrlvit", 0, str(out))
    assert all("rows in" in m for m in msgs), msgs
    assert "skipped" in again
    return out


def _common(rows):
    for r in rows:
        assert r["split_seed"] == 1000 + r["seed"]
        assert r["data_source"].startswith("real: D2")
        assert r["job_seconds"] >= 0
        if r["kind"] not in ("imb_inlp", "imb_deffit", "imb_recall", "timing", "timing_meta"):
            assert r["key_seed"] == 7_000_000 + 1000 * r["seed"] + core.CONFIGS.index(r["cfg"])


def test_imbalance_mode(results):
    for s in SPLITS:
        rows = _read(results / f"imb_ctrlvit_s{s}.jsonl")
        _common(rows)
        kinds = [r["kind"] for r in rows]
        assert kinds.count("imb_weight") == 16 and kinds.count("imb_sub") == 16
        assert kinds.count("imb_defbal") == 8 and kinds.count("imb_deffit") == 2
        assert kinds.count("imb_inlp") == (4 if s in (0, 1) else 0)
        for r in rows:
            for k in ("lin_bal", "lin_unbal", "knn_prior", "knn_noprior", "mlp_bal", "mlp_unbal", "lin", "knn",
                      "mlp", "rec_lin", "rec_knn"):
                if k in r:
                    assert 0.0 <= r[k] <= 1.0
        sub = [r for r in rows if r["kind"] == "imb_sub"]
        assert {r["balance_mode"] for r in sub if r["attr"] == "src"} == {"units"}
        assert {r["balance_mode"] for r in sub if r["attr"] != "src"} == {"images"}
        assert all(r["min_class"] == r["max_class"] for r in sub if r["balance_mode"] == "images")
        rec = [r for r in rows if r["kind"] == "imb_recall"]
        assert {r["erasure"] for r in rec} == {"none", "leace", "leace_db"} and {r["cfg"] for r in rec} == {"rp256"}
        # the weighted fit leaves no weighted cross-covariance on its own rows; the subset fit none on the subset
        for r in (r for r in rows if r["kind"] == "imb_deffit"):
            assert r["cov_after_fit"] < 1e-10
        dsub = next(r for r in rows if r["kind"] == "imb_deffit" and r["erasure"] == "leace_defsub")
        assert dsub["fit_max_source"] < dsub["fit_min_source"] + 5 * 5       # less than one unit of overshoot


def test_hyper_mode(results):
    rows = _read(results / "hyp_ctrlvit_s0.jsonl")
    _common(rows)
    probes = [r["probe"] for r in rows]
    assert probes.count("lin") == 16 and probes.count("knn") == 16 and probes.count("mlp") == 4
    for r in rows:
        assert set(r["cv"]) and r["n_folds"] == 3
        if str(r["selected"]) == str(r["default"]) or (r["probe"] == "lin" and float(r["selected"]) == 1.0):
            assert r["ba_tuned"] == r["ba_default"]
    assert {(r["erasure"], r["cfg"], r["attr"]) for r in rows if r["probe"] == "mlp"} == \
        {(e, c, a) for e, c in (("none", "raw"), ("none", "rp256")) for a in ("src", "dev")}


def test_timing_mode(results):
    rows = _read(results / "tim_ctrlvit_s0.jsonl")
    _common(rows)
    ops = {r["op"] for r in rows if r["kind"] == "timing"}
    assert len(ops) == 15 and "hnsw_query_bh512" in ops and "inlp_iteration" in ops
    assert all(len(r["seconds_all"]) == 2 and r["seconds_median"] >= 0 for r in rows if r["kind"] == "timing")
    meta = next(r for r in rows if r["kind"] == "timing_meta")
    assert meta["threads"] == 1 and meta["peak_rss_mb"] > 0


def test_aggregate(results, tmp_path):
    from scripts.aggregate import Macros
    from scripts.aggregate_c2a import aggregate
    M = Macros()
    done = aggregate(results, tmp_path, M, strict=False)
    assert set(done) == {"imbalance", "hyper", "timing"}
    keys = set(M.d)
    assert all(k.startswith("xa") and k.isalpha() for k in keys)
    for k in ("xanoweightlinmean", "xanoweightknnmaxabs", "xanoweightmlpmean", "xabalsublinmean",
              "xabalsubknndbabove", "xadefsublinmean", "xadefwknnmaxabs", "xarecallrhomin", "xarecallrhomax",
              "xainlpsubeightlinmean", "xahypmeandiff", "xahypmaxdiff", "xahypknnleacedbmeandiff",
              "xahypmlprawmaxdiff", "xahypflips", "xahypknndbabovetuned", "xatimeleacefitctrlvit",
              "xatimehnswquerybhctrlvit", "xapeakmemctrlvit"):
        assert k in keys, k
    tex = M.tex()
    assert "\\Rxahypmeandiff" in tex
    gen = tmp_path / "generated"
    for f in ("tab_s_imbalance_rows.tex", "tab_s_imbalance_def_rows.tex", "tab_s_hyper_rows.tex",
              "tab_s_cost_cpu_rows.tex"):
        txt = (gen / f).read_text()
        assert txt.strip() and "nan" not in txt.lower()
    assert len((gen / "tab_s_imbalance_rows.tex").read_text().splitlines()) == 4 * 3 + 3
    for f in ("imbalance_summary.csv", "imbalance_def_fit.csv", "class_recall.csv", "class_recall_spearman.csv",
              "inlp_balanced.csv", "hyper_selected.csv", "cost_cpu.csv", "c2a_completeness.csv"):
        assert (gen / "supplement" / f).exists(), f


# ----------------------------------------------------------------------------------------------------------------------
# helper equivalences
# ----------------------------------------------------------------------------------------------------------------------
def _data(seed=0, n=400, d=40, k=4):
    rng = np.random.default_rng(seed)
    y = rng.choice(np.array([f"c{i}" for i in range(k)]), n, p=[0.55, 0.25, 0.15, 0.05][:k])
    mu = rng.standard_normal((k, d))
    x = mu[np.searchsorted(np.unique(y), y)] * 0.8 + rng.standard_normal((n, d))
    g = np.array([f"u{i // 4}" for i in range(n)])
    return x, y, g


def test_default_probes_match_core():
    from scripts.run_revision import probe_mlp_grouped
    x, y, g = _data()
    tr, te = np.arange(300), np.arange(300, 400)
    assert xa.linear(x[tr], y[tr], x[te], y[te])["ba"] == pytest.approx(core.probe_linear(x[tr], y[tr], x[te],
                                                                                          y[te])["ba"])
    assert xa.knn(x[tr], y[tr], x[te], y[te])["ba"] == pytest.approx(core.probe_knn(x[tr], y[tr], x[te],
                                                                                    y[te])["ba"])
    assert xa.mlp_grouped(x[tr], y[tr], g[tr], x[te], y[te], 3)["ba"] == \
        pytest.approx(probe_mlp_grouped(x[tr], y[tr], g[tr], x[te], y[te], 3)["ba"])
    nn = xa.sorted_neighbours(x[tr], x[te], 31)
    for k in (1, 5, 31):
        assert np.array_equal(xa.knn_from_neighbours(nn, y[tr], k), xa.knn_from_neighbours(
            xa.sorted_neighbours(x[tr], x[te], k), y[tr], k))


def test_weighted_leace():
    x, y, _ = _data(1)
    z = core.onehot(y)[0]
    a = core.Leace().fit(x, z)
    b = xa.WeightedLeace().fit(x, z)
    assert np.allclose(a.transform(x), b.transform(x))
    w = xa.equal_class_weights(y)
    assert np.isclose(w.sum(), 1.0) and np.allclose([w[y == c].sum() for c in np.unique(y)], 1 / 4)
    xe = xa.WeightedLeace().fit(x, z, w).transform(x)
    assert xa.max_cross_cov(xe, z, w) < 1e-10
    # weights constant within classes of z: every class mean is still equalised, but by a different (weighted) edit
    assert xa.max_cross_cov(xe, z) < 1e-10
    assert not np.allclose(xe, a.transform(x))


def test_balanced_subset_and_select():
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b", "c"], [40, 120, 200])
    g = np.concatenate([np.repeat([f"a{i}" for i in range(10)], 4), np.repeat([f"b{i}" for i in range(30)], 4),
                        np.repeat([f"c{i}" for i in range(50)], 4)])
    pos, mode = xa.balanced_subset(y, g, rng)
    assert mode == "units"
    cnt = xa.class_counts(y[pos])
    assert cnt == {"a": 40, "b": 40, "c": 40}
    for u in np.unique(g[pos]):                       # whole units only
        assert (g[pos] == u).sum() == (g == u).sum()
    y2 = y.copy()
    y2[::2] = "a"                                      # classes now vary within units
    pos2, mode2 = xa.balanced_subset(y2, g, rng)
    assert mode2 == "images" and len(set(xa.class_counts(y2[pos2]).values())) == 1
    assert xa.select({0.1: 0.5, 1.0: 0.5, 10.0: 0.4}, 1.0) == 1.0
    assert xa.select({0.1: 0.6, 1.0: 0.5}, 1.0) == 0.1
    assert xa.select({1: 0.5, 5: 0.5, 15: 0.4}, 15) == 1
    assert len(xa.grouped_folds(y, g, 3)) == 3
    for a, b in xa.grouped_folds(y, g, 3):
        assert not set(g[a]) & set(g[b])
