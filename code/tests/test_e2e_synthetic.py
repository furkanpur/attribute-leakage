"""End-to-end run of the grid and INLP jobs on a synthetic corpus (no real data)."""
import json

import numpy as np
import pandas as pd

import attrleak.core as core


def _fake_corpus(n_fingers=300, per=5, seed=0):
    rng = np.random.default_rng(seed)
    srcs = ["casia_v5", "polyu_cross", "sd302", "sd301", "fvc2000"]
    rows = []
    for f in range(n_fingers):
        s = srcs[f % len(srcs)]
        subj = f // 4
        for k in range(per):
            dev = rng.choice(list("CEGKMPRSUV")) if s == "sd302" else ""
            cap = rng.choice(["plain", "roll", "slap"]) if s in ("sd301", "sd302") else "contact"
            rows.append({"identity": f"{s}:{subj}:{f}", "source": s, "subject": str(subj), "finger": str(f),
                         "device": dev, "capture": cap, "dpi": "", "path": f"images/{s}/{f}_{k}.png"})
    man = pd.DataFrame(rows)
    nf = rng.integers(0, 90, len(man)).astype(float)
    nf[rng.random(len(man)) < 0.05] = np.nan
    lab = {"src": man.source.to_numpy(),
           "dev": np.where(man.source == "sd302", man.device, core.OTHER),
           "imp": np.where(man.source.isin(["sd301", "sd302"]), man.capture, core.OTHER)}
    inq = (man.source == "casia_v5").to_numpy() & np.isfinite(nf)
    t1, t2 = np.quantile(nf[inq], [1 / 3, 2 / 3])
    lab["qual"] = np.where(inq, np.where(nf <= t1, "q1", np.where(nf <= t2, "q2", "q3")), core.OTHER)
    ids = man.identity.to_numpy().astype(str)
    groups = np.where(man.source.isin(list(core.SUBJECT_SOURCES)),
                      man.source + ":s:" + man.subject, man.identity).astype(str)
    c = core.Corpus(man=man, labels=lab, nfiq2=nf, ids=ids, groups=groups)
    c.qual_cuts = (t1, t2)
    return c


def _fake_emb(c, d=600, seed=1):
    rng = np.random.default_rng(seed)
    _, fi = np.unique(c.ids, return_inverse=True)
    _, si = np.unique(c.labels["src"], return_inverse=True)
    x = rng.standard_normal((fi.max() + 1, d))[fi] * 2 + rng.standard_normal((si.max() + 1, d))[si] \
        + rng.standard_normal((len(fi), d))
    return core.l2n(x)


def test_grid_and_inlp_jobs_run(tmp_path, monkeypatch):
    import scripts.run_grid as rg
    import scripts.run_inlp as ri
    c = _fake_corpus()
    e = _fake_emb(c)
    for mod in (rg, ri):
        monkeypatch.setattr(mod, "load_corpus", lambda *a, **k: c)
        monkeypatch.setattr(mod, "load_embeddings", lambda name: e.copy())
    rows = []
    for era in ("none", "leace", "leace_db"):
        msg = rg.run_job("deepprint", 0, era, core.CONFIGS, str(tmp_path), True, 2)
        assert "rows in" in msg
        rows += [json.loads(l) for l in open(tmp_path / f"grid_deepprint_s0_{era}.jsonl")]
    kinds = {r["kind"] for r in rows}
    assert {"leace_fit", "leace_db_fit", "attack", "utility", "keydisp"} <= kinds
    eras = {r.get("erasure") for r in rows if r["kind"] == "attack"}
    assert {"none", "leace", "leace_db", "leace_src", "leace_dev", "leace_imp", "leace_qual"} <= eras
    cfgs = {r.get("cfg") for r in rows if r["kind"] == "utility"}
    assert set(core.CONFIGS) <= cfgs
    fit = [r for r in rows if r["kind"] == "leace_fit"][0]
    assert fit["cov_after"] < 1e-10
    # Proposition 1: raw and rp_full give the same linear and k-NN balanced accuracy
    att = pd.DataFrame([r for r in rows if r["kind"] == "attack" and r["erasure"] == "none"])
    raw = att[att.cfg == "raw"].set_index("attr")
    full = att[att.cfg == "rp_full"].set_index("attr")
    assert np.allclose(raw.knn_ba, full.knn_ba, atol=1e-9)
    assert np.allclose(raw.lin_ba, full.lin_ba, atol=2e-3)
    assert "skipped" in rg.run_job("deepprint", 0, "none", core.CONFIGS, str(tmp_path), True, 2)
    monkeypatch.setattr(ri, "TS", (1, 2))
    msg = ri.run_job("deepprint", 0, str(tmp_path))
    assert "rows in" in msg


def test_budget_job_runs(tmp_path, monkeypatch):
    import scripts.run_budget as rb
    c = _fake_corpus()
    e = _fake_emb(c)
    monkeypatch.setattr(rb, "load_corpus", lambda *a, **k: c)
    monkeypatch.setattr(rb, "load_embeddings", lambda name: e.copy())
    assert "rows in" in rb.run_job("vitb", 0, str(tmp_path))


def test_revision_jobs_pair_with_grid(tmp_path, monkeypatch):
    """The revision analyses reproduce the main grid exactly where they overlap (same splits, keys and erasers)."""
    import scripts.run_grid as rg
    import scripts.run_revision as rv
    c = _fake_corpus()
    e = _fake_emb(c)
    for mod in (rg, rv):
        monkeypatch.setattr(mod, "load_corpus", lambda *a, **k: c)
        monkeypatch.setattr(mod, "load_embeddings", lambda name: e.copy())
    for era in ("none", "leace", "leace_db"):
        rg.run_job("vitb", 0, era, ("raw", "rp256"), str(tmp_path), False, 0)
    for part in rv.PARTS:
        assert "rows in" in rv.run_job("vitb", 0, part, str(tmp_path))
    grid = pd.DataFrame([json.loads(ln) for era in ("none", "leace", "leace_db")
                         for ln in open(tmp_path / f"grid_vitb_s0_{era}.jsonl")])
    rev = pd.DataFrame([json.loads(ln) for p in rv.PARTS for ln in open(tmp_path / f"rev_vitb_s0_{p}.jsonl")])
    assert {"support", "fit", "leak", "six_source", "verif", "utility", "nn_overlap", "nmi_null", "halves",
            "halves_leak", "mlp_overlap", "mlp_grouped", "dev_crosswalk", "dev_within_type",
            "imp_transfer"} <= set(rev.kind)
    att = grid[grid.kind == "attack"].set_index(["erasure", "cfg", "attr"])
    leak = rev[rev.kind == "leak"].set_index(["erasure", "cfg", "attr"])
    for key in att.index:
        assert abs(att.loc[key, "lin_ba"] - leak.loc[key, "lin_all"]) < 1e-12
        assert abs(att.loc[key, "knn_ba"] - leak.loc[key, "knn_all"]) < 1e-12
        assert abs(att.loc[key, "clu_nmi"] - leak.loc[key, "nmi_all"]) < 1e-12
    ut = grid[grid.kind == "utility"].set_index(["erasure", "cfg"])
    ver = rev[rev.kind == "verif"].set_index(["erasure", "cfg"])
    for key in ut.index:
        assert abs(ut.loc[key, "eer"] - ver.loc[key, "eer"]) < 1e-9
        assert abs(ut.loc[key, "tar_fmr01"] - ver.loc[key, "tar_fmr01"]) < 1e-9
    # halves: the matched fit has the size of DEF; LEACE zeroes the cross-covariance on its own fitting rows
    h = rev[rev.kind == "halves"].iloc[0]
    assert h.n_fit["leace_mA"] == h.n_fit["leace"] < h.n_fit["leace_dbA"]
    hl = rev[rev.kind == "halves_leak"]
    assert hl.cov_fit.max() < 1e-10
    # the gallery-fitted eraser zeroes the cross-covariance on DEF + gallery, not on the held-out queries
    fit = rev[rev.kind == "fit"].set_index("erasure")
    assert fit.loc["leace_gal", "cov_qry"] > fit.loc["leace_db", "cov_qry"]
    # grouped MLP validation never shares a partition unit with the fitting rows (checked inside), and ran
    mg = rev[rev.kind == "mlp_grouped"]
    assert (mg.n_val_units > 0).any() and mg.ba.between(0, 1).all()


def test_grouped_val_mask_keeps_units_whole():
    import scripts.run_revision as rv
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 5)
    y = np.repeat(np.array(["a", "b"] * 20), 5)
    m = rv.grouped_val_mask(y, g, rng)
    assert m.any() and not (set(g[m]) & set(g[~m]))
    y2 = np.tile(np.array(["p", "q", "r", "s", "t"]), 40)          # several classes inside each unit
    m2 = rv.grouped_val_mask(y2, g, rng)
    assert m2.any() and not (set(g[m2]) & set(g[~m2])) and set(y2[~m2]) == set(y2)


def test_revision2_jobs(tmp_path, monkeypatch):
    """The instrumented MLP re-run reproduces the main grid; LEACE leaves no out-of-fold affine advantage on its
    fitting set, while the unerased embeddings carry one."""
    import scripts.run_grid as rg
    import scripts.run_revision as rv
    import scripts.run_revision2 as rv2
    c = _fake_corpus()
    e = _fake_emb(c)
    for mod in (rg, rv):
        monkeypatch.setattr(mod, "load_corpus", lambda *a, **k: c)
        monkeypatch.setattr(mod, "load_embeddings", lambda name: e.copy())
    rg.run_job("vitb", 0, "none", ("raw", "rp256"), str(tmp_path), False, 0)
    for part in ("mlp", "ce_leace_mA", "ce_none"):
        assert "rows in" in rv2.run_job("vitb", 0, part, str(tmp_path))
    grid = pd.DataFrame([json.loads(ln) for ln in open(tmp_path / "grid_vitb_s0_none.jsonl")])
    att = grid[grid.kind == "attack"].set_index(["cfg", "attr"])
    ms = pd.DataFrame([json.loads(ln) for ln in open(tmp_path / "rev2_vitb_s0_mlp.jsonl")]).set_index(["cfg", "attr"])
    for key in ms.index:
        assert abs(ms.loc[key, "mlp_ba"] - att.loc[key, "mlp_ba"]) < 1e-12
    assert (ms.val_rows_with_copy > 0).any() and (ms.n_shared_units <= ms.n_val_units).all()
    ce = pd.DataFrame([json.loads(ln) for ln in open(tmp_path / "rev2_vitb_s0_ce_leace_mA.jsonl")])
    assert (ce[ce["pop"] == "fit"].dce < 0.05).all()
    ce0 = pd.DataFrame([json.loads(ln) for ln in open(tmp_path / "rev2_vitb_s0_ce_none.jsonl")])
    assert (ce0[(ce0.attr == "src")].dce > 0.1).all()
