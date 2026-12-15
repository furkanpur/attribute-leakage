"""Second set of revision analyses on the splits, keys and erasers of run_grid.py. Writes JSON lines of aggregate
metrics only (image-level pair lists of the duplicate screen go to <out>/private/ and stay on the server).

--what perclass     (R3-21) one job = (encoder, split). Per-class precision, recall and F1 and confusion counts of
                    the linear, grouped-MLP and k-NN probes for every attribute, on raw and RP-256 templates, without
                    erasure and after joint LEACE fitted on DEF or on DEF + all targets (DB), before RP-256.
--what devpairs     (R3-11) one job = (encoder, split). Within NIST SD302, every pair of device codes that record the
                    same impression type (taken from the corpus labels): binary linear and k-NN probes, ATK trains and
                    TGT tests, raw and RP-256, no erasure (chance 50%).
--what randgallery  (R1-7, R3-23) one job = (encoder, split). The identification gallery holds one TGT image per
                    finger drawn uniformly at random (seed 5,000,000 + 1000 s + r, r = 0..draws-1; the first-image
                    gallery of run_revision.py is recomputed as draw "first"). Leakage on gallery and queries without
                    erasure and with LEACE fitted on DEF, DEF + gallery (GAL) and DEF + all targets (DB); raw and
                    RP-256; linear and k-NN; verification and HNSW identification; gallery composition.
--what deftertiles  (R3-10) one job = (encoder, split). QUAL tiers from the NFIQ 2 tertiles of the DEF
                    CASIA-FingerprintV5 images only; agreement with the global tiers; the QUAL probes (linear, grouped
                    MLP, k-NN; raw and RP-256; none / LEACE DEF / LEACE DB, joint eraser with the QUAL labels of the
                    same definition) with the global and with the DEF-only labels.
--what dupscreen    (R3-23) one job (default encoder ctrlvit, all images). Pairs of different fingers whose cosine
                    exceeds the FMR = 0.001% point of the within-source impostor scores, and the maximum within-source
                    impostor score; counts within and across sources, and per split the pairs that fall in different
                    partitions.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier

import scripts.run_revision as rv
from attrleak.core import (ATTRS, CONFIGS, OTHER, Leace, _balanced_resample, _scale, l2n, onehot, probe_knn,
                           probe_linear, split_groups, utility)
from attrleak.extra_b import (agreement, class_order, composition, def_tertile_labels, dup_screen, gallery_order,
                              gallery_seed, per_class, random_gallery, set_pair_counts)

WHATS = ("perclass", "devpairs", "randgallery", "deftertiles", "dupscreen")
ENCS = ("fingervit", "vitl", "deepprint", "vitb", "ctrlvit")          # longest jobs first
CFGS = ("raw", "rp256")
DATA_SOURCE = "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"
DRAWS = 3
FMR_STRICT = 1e-5


def key_seed(seed_idx: int, cfg: str) -> int:
    return 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)           # the key of run_grid.py for this split


# ----------------------------------------------------------------------------------------------------------------------
# Grouped-validation MLP that also returns its predictions
# ----------------------------------------------------------------------------------------------------------------------
def mlp_grouped_pred(f_tr, y_tr, g_tr, f_te, y_te, seed: int, patience: int = 10, max_epochs: int = 300,
                     tol: float = 1e-4) -> dict:
    """run_revision.probe_mlp_grouped, step for step (same random stream), plus the test predictions."""
    a, b = _scale(f_tr, f_te)
    rng = np.random.default_rng(seed)
    vmask = rv.grouped_val_mask(y_tr, g_tr, rng)
    fit = np.flatnonzero(~vmask)
    idx = fit[_balanced_resample(y_tr[fit], rng)]
    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, random_state=seed)
    classes = np.unique(y_tr)
    av, yv = a[vmask], y_tr[vmask]
    best, stall, state, ep = -np.inf, 0, None, 0
    for ep in range(1, max_epochs + 1):
        clf.partial_fit(a[idx], y_tr[idx], classes=classes)
        sc = balanced_accuracy_score(yv, clf.predict(av)) if len(yv) else -clf.loss_
        if sc > best + tol:
            best, stall = sc, 0
            state = ([w.copy() for w in clf.coefs_], [c.copy() for c in clf.intercepts_])
        else:
            stall += 1
            if stall >= patience:
                break
    clf.coefs_, clf.intercepts_ = state
    p = clf.predict(b)
    return {"ba": float(balanced_accuracy_score(y_te, p)), "epochs": ep, "val_ba": float(best),
            "n_val": int(vmask.sum()), "n_val_units": int(len(np.unique(g_tr[vmask]))), "pred": p}


def _erasers(x, z, dd, tg) -> dict:
    db = np.concatenate([dd, tg])
    return {"none": x, "leace": Leace().fit(x[dd], z[dd]).transform(x), "leace_db": Leace().fit(x[db], z[db]).transform(x)}


def _ba(y, p, mask) -> float:
    return rv.ba_on(y, p, mask)


# ----------------------------------------------------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------------------------------------------------
def perclass(enc: str, seed_idx: int, base: dict, cfgs=CFGS) -> list:
    c, sp, x, z, p0 = rv._setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    lines = []
    for era, xe in _erasers(x, z, dd, tg).items():
        for cfg in cfgs:
            t = rv._templates(cfg, xe, c, dd, seed_idx, p0)
            for a in ATTRS:
                y = c.labels[a]
                tr, te = rv.in_scope(atk, y), rv.in_scope(tg, y)
                classes = class_order(y)
                mlp = mlp_grouped_pred(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx)
                preds = {"lin": probe_linear(t[tr], y[tr], t[te], y[te], return_pred=True)["pred"],
                         "mlp": mlp.pop("pred"),
                         "knn": probe_knn(t[tr], y[tr], t[te], y[te], return_pred=True)["pred"]}
                for probe, p in preds.items():
                    r = {"kind": "perclass", **base, "erasure": era, "cfg": cfg, "key_seed": key_seed(seed_idx, cfg),
                         "attr": a, "probe": probe, "n_train": int(len(tr)), "n_test": int(len(te)),
                         **per_class(y[te], p, classes)}
                    if probe == "mlp":
                        r.update({f"mlp_{k}": v for k, v in mlp.items() if k != "ba"})
                    lines.append(r)
    return lines


def dev_pairs_of(c) -> list[tuple[str, str, str]]:
    """(impression type, device a, device b) for every pair of SD302 device codes that record a common impression
    type, from the corpus labels (the crosswalk of run_revision.py part b)."""
    src, dev, imp = c.labels["src"], c.labels["dev"], c.labels["imp"]
    sd = src == "sd302"
    out = []
    for ty in np.unique(imp[sd]):
        devs = sorted(str(d) for d in np.unique(dev[sd & (imp == ty)]))
        out += [(str(ty), d1, d2) for d1, d2 in itertools.combinations(devs, 2)]
    return out


def devpairs(enc: str, seed_idx: int, base: dict, cfgs=CFGS) -> list:
    c, sp, x, z, p0 = rv._setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    src, dev, imp = c.labels["src"], c.labels["dev"], c.labels["imp"]
    sd = np.flatnonzero(src == "sd302")
    cross = {}
    for d in np.unique(dev[sd]):
        ty, cnt = np.unique(imp[sd][dev[sd] == d], return_counts=True)
        cross[str(d)] = {str(k): int(v) for k, v in zip(ty, cnt)}
    pairs = dev_pairs_of(c)
    lines = [{"kind": "devpairs_crosswalk", **base, "crosswalk": cross, "n_pairs": len(pairs)}]
    for cfg in cfgs:
        t = rv._templates(cfg, x, c, dd, seed_idx, p0)
        for ty, d1, d2 in pairs:
            sel = lambda rows: rows[(src[rows] == "sd302") & (imp[rows] == ty) & np.isin(dev[rows], [d1, d2])]  # noqa: E731
            tr, te = sel(atk), sel(tg)
            r = {"kind": "devpairs", **base, "erasure": "none", "cfg": cfg, "key_seed": key_seed(seed_idx, cfg),
                 "imp": ty, "pair": f"{d1}-{d2}", "dev_a": d1, "dev_b": d2, "chance": 0.5,
                 "n_tr_a": int((dev[tr] == d1).sum()), "n_tr_b": int((dev[tr] == d2).sum()),
                 "n_te_a": int((dev[te] == d1).sum()), "n_te_b": int((dev[te] == d2).sum()),
                 "lin": float("nan"), "knn": float("nan")}
            if min(r["n_tr_a"], r["n_tr_b"], r["n_te_a"], r["n_te_b"]) == 0:
                r["skipped"] = "a device has no image in ATK or TGT"
            else:
                r["lin"] = float(probe_linear(t[tr], dev[tr], t[te], dev[te])["ba"])
                if len(tr) > 15:
                    r["knn"] = float(probe_knn(t[tr], dev[tr], t[te], dev[te])["ba"])
            lines.append(r)
    return lines


def randgallery(enc: str, seed_idx: int, base: dict, cfgs=CFGS, draws: int = DRAWS) -> list:
    c, sp, x, z, p0 = rv._setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    lines = []
    fixed = _erasers(x, z, dd, tg)
    for era in ("leace", "leace_db"):
        lines.append({"kind": "rg_fit", **base, "draw": "-", "erasure": era,
                      "n_fit": int(len(dd) + (len(tg) if era == "leace_db" else 0))})
    # templates and test predictions of the gallery-independent pipelines, computed once
    tmpl, preds = {}, {}

    def predict(era, cfg, t):
        for a in ATTRS:
            y = c.labels[a]
            tr, te = rv.in_scope(atk, y), rv.in_scope(tg, y)
            preds[(era, cfg, a)] = {
                "lin": probe_linear(t[tr], y[tr], t[te], y[te], return_pred=True)["pred"],
                "knn": probe_knn(t[tr], y[tr], t[te], y[te], return_pred=True)["pred"]}

    for era, xe in fixed.items():
        for cfg in cfgs:
            tmpl[(era, cfg)] = rv._templates(cfg, xe, c, dd, seed_idx, p0)
            predict(era, cfg, tmpl[(era, cfg)])

    galleries = [("first", None, *rv.gallery_split(c.ids, tg))]
    galleries += [(str(r), gallery_seed(seed_idx, r), *random_gallery(c.ids, tg, gallery_seed(seed_idx, r)))
                  for r in range(draws)]
    for draw, gseed, gal, qry in galleries:
        gb = {**base, "draw": draw, "gallery_seed": gseed}
        lines.append({"kind": "rg_composition", **gb, "n_gal": int(len(gal)), "n_qry": int(len(qry)),
                      **composition(c.labels, gal)})
        rows = np.concatenate([dd, gal])
        le = Leace().fit(x[rows], z[rows])
        xg = le.transform(x)
        lines.append({"kind": "rg_fit", **gb, "erasure": "leace_gal", "n_fit": int(len(rows)), "rank": int(le.rank),
                      "cov_gal": rv.max_cross_cov(xg[gal], z[gal]), "cov_qry": rv.max_cross_cov(xg[qry], z[qry])})
        for cfg in cfgs:
            tmpl[("leace_gal", cfg)] = rv._templates(cfg, xg, c, dd, seed_idx, p0)
            predict("leace_gal", cfg, tmpl[("leace_gal", cfg)])
        order = gallery_order(gal, qry)
        for era in ("none", "leace", "leace_gal", "leace_db"):
            for cfg in cfgs:
                t = tmpl[(era, cfg)]
                for a in ATTRS:
                    y = c.labels[a]
                    te = rv.in_scope(tg, y)
                    is_gal = np.isin(te, gal)
                    r = {"kind": "rg_leak", **gb, "erasure": era, "cfg": cfg, "key_seed": key_seed(seed_idx, cfg),
                         "attr": a, "n_te": int(len(te)), "n_gal": int(is_gal.sum()),
                         "k_gal": int(len(np.unique(y[te][is_gal]))), "k_qry": int(len(np.unique(y[te][~is_gal])))}
                    for probe, p in preds[(era, cfg, a)].items():
                        r[f"{probe}_all"] = _ba(y[te], p, np.ones(len(te), bool))
                        r[f"{probe}_gal"] = _ba(y[te], p, is_gal)
                        r[f"{probe}_qry"] = _ba(y[te], p, ~is_gal)
                    lines.append(r)
                lines.append({"kind": "rg_utility", **gb, "erasure": era, "cfg": cfg,
                              "key_seed": key_seed(seed_idx, cfg), **utility(t[order], c.ids[order], False)})
    return lines


def deftertiles(enc: str, seed_idx: int, base: dict, cfgs=CFGS) -> list:
    c, sp, x, z, p0 = rv._setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    src = c.labels["src"]
    q_glob = c.labels["qual"]
    names = class_order(q_glob)                    # low, mid, high in the corpus's own label names
    if len(names) != 3:
        raise RuntimeError(f"expected three QUAL tiers, got {names}")
    q_def, cuts = def_tertile_labels(c.nfiq2, src, dd, names)
    if not np.array_equal(q_def != OTHER, q_glob != OTHER):
        raise RuntimeError("DEF-only tiers change the QUAL scope")
    ag = {"kind": "dt_agreement", **base, "cuts_def": list(cuts),
          "cuts_global": [float(v) for v in getattr(c, "qual_cuts", (np.nan, np.nan))]}
    for nm, rows in (("all", np.arange(len(src))), ("def", dd), ("atk", atk), ("tgt", tg)):
        rr = rows[q_glob[rows] != OTHER]
        a = agreement(q_glob[rr], q_def[rr])
        ag.update({f"{k}_{nm}": v for k, v in a.items()})
        cls, cnt = np.unique(q_def[rr], return_counts=True)
        ag[f"classes_def_{nm}"] = {str(k): int(v) for k, v in zip(cls, cnt)}
    lines = [ag]
    z_def = np.hstack([onehot(c.labels[a])[0] for a in ATTRS if a != "qual"] + [onehot(q_def)[0]])
    for labels, zz, yq in (("global", z, q_glob), ("deftert", z_def, q_def)):
        tr, te = rv.in_scope(atk, yq), rv.in_scope(tg, yq)
        for era, xe in _erasers(x, zz, dd, tg).items():
            for cfg in cfgs:
                t = rv._templates(cfg, xe, c, dd, seed_idx, p0)
                mlp = mlp_grouped_pred(t[tr], yq[tr], c.groups[tr], t[te], yq[te], seed_idx)
                lines.append({"kind": "dt_probe", **base, "labels": labels, "erasure": era, "cfg": cfg,
                              "key_seed": key_seed(seed_idx, cfg), "attr": "qual", "n_train": int(len(tr)),
                              "n_test": int(len(te)),
                              "lin_ba": float(probe_linear(t[tr], yq[tr], t[te], yq[te])["ba"]),
                              "mlp_ba": mlp["ba"], "mlp_epochs": mlp["epochs"],
                              "knn_ba": float(probe_knn(t[tr], yq[tr], t[te], yq[te])["ba"])})
    return lines


def dupscreen(enc: str, splits: list[int], base: dict, out: str, fmr: float = FMR_STRICT) -> list:
    c = rv.load_corpus(rv.MANIFEST, rv.GRIP_MANIFEST)
    e = rv.load_embeddings(enc)
    src = c.labels["src"]
    f = l2n(e - e.mean(0))
    res = dup_screen(f, c.ids, src, fmr=fmr)
    pi, pj, ps = res["pi"], res["pj"], res["ps"]
    same = src[pi] == src[pj]
    above_max = ps > res["thr_max"]

    def by_source_pair(mask):
        keys = ["|".join(sorted((a, b))) for a, b in zip(src[pi][mask], src[pj][mask])]
        k, n = np.unique(np.array(keys, dtype=str), return_counts=True) if keys else ([], [])
        return {str(a): int(b) for a, b in zip(k, n)}

    lines = [{"kind": "dup_summary", **base, "embedding": "l2n(e - corpus mean)", "n_images": int(len(src)),
              "fmr_target": fmr, "n_imp_within": res["n_imp_within"], "k_top": res["k_top"],
              "thr": res["thr"], "fmr_at_thr": res["fmr_at_thr"], "thr_max": res["thr_max"],
              "n_thr_within": int(same.sum()), "n_thr_across": int((~same).sum()),
              "n_max_within": int((same & above_max).sum()), "n_max_across": int((~same & above_max).sum()),
              "thr_by_source_pair": by_source_pair(np.ones(len(pi), bool)),
              "max_by_source_pair": by_source_pair(above_max)}]
    for s in splits:
        sp = split_groups(c, 1000 + s)
        for thr_name, mask in (("thr", np.ones(len(pi), bool)), ("max", above_max)):
            lines.append({"kind": "dup_split", **base, "split": s, "split_seed": 1000 + s, "threshold": thr_name,
                          **set_pair_counts(pi[mask], pj[mask], sp)})
    # image-level pairs stay on the server (never copied back)
    priv = Path(out) / "private"
    priv.mkdir(parents=True, exist_ok=True)
    paths = c.man["path"].astype(str).to_numpy()
    with open(priv / f"dupscreen_pairs_{enc}.csv", "w") as fh:
        fh.write("i,j,score,above_max,src_i,src_j,id_i,id_j,path_i,path_j\n")
        for a, b, v, m in zip(pi, pj, ps, above_max):
            fh.write(f"{a},{b},{v:.6f},{int(m)},{src[a]},{src[b]},{c.ids[a]},{c.ids[b]},{paths[a]},{paths[b]}\n")
    return lines


# ----------------------------------------------------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------------------------------------------------
def job_path(out: str, what: str, enc: str, seed_idx) -> Path:
    if what == "dupscreen":
        return Path(out) / f"x2_dupscreen_{enc}.jsonl"
    return Path(out) / f"x2_{what}_{enc}_s{seed_idx}.jsonl"


def run_job(what: str, enc: str, seed_idx, out: str, opts: dict | None = None) -> str:
    """One job = (analysis, encoder, split); for dupscreen `seed_idx` is the list of splits."""
    opts = opts or {}
    t0 = time.time()
    path = job_path(out, what, enc, seed_idx)
    if path.exists():
        return f"{what} {enc} s{seed_idx}: exists, skipped"
    if what == "dupscreen":
        base = {"enc": enc, "what": what, "seed": None, "split_seed": None,
                "split_seeds": [1000 + s for s in seed_idx], "key_seed": None, "data_source": DATA_SOURCE}
        lines = dupscreen(enc, list(seed_idx), base, out, fmr=opts.get("fmr", FMR_STRICT))
    else:
        cfgs = tuple(opts.get("cfgs", CFGS))
        base = {"enc": enc, "what": what, "seed": seed_idx, "split_seed": 1000 + seed_idx,
                "key_seeds": {cfg: key_seed(seed_idx, cfg) for cfg in cfgs}, "data_source": DATA_SOURCE}
        if what == "randgallery":
            lines = randgallery(enc, seed_idx, base, cfgs, opts.get("draws", DRAWS))
        else:
            lines = {"perclass": perclass, "devpairs": devpairs, "deftertiles": deftertiles}[what](
                enc, seed_idx, base, cfgs)
    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.part")
    tmp.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    tmp.rename(path)
    return f"{what} {enc} s{seed_idx}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, help=",".join(WHATS) + " (comma-separated)")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default=None, help="default: all five (dupscreen: ctrlvit)")
    ap.add_argument("--seeds", type=int, default=5, help="splits 0..N-1")
    ap.add_argument("--splits", default=None, help="comma-separated split indices (overrides --seeds)")
    ap.add_argument("--cfgs", default=",".join(CFGS))
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--fmr", type=float, default=FMR_STRICT)
    ap.add_argument("--workers", type=int, default=25)
    args = ap.parse_args()
    whats = args.what.split(",")
    for w in whats:
        if w not in WHATS:
            raise SystemExit(f"unknown --what {w}")
    splits = [int(s) for s in args.splits.split(",")] if args.splits else list(range(args.seeds))
    opts = {"cfgs": args.cfgs.split(","), "draws": args.draws, "fmr": args.fmr}
    jobs = []
    for w in whats:
        encs = args.encoders.split(",") if args.encoders else (["ctrlvit"] if w == "dupscreen" else list(ENCS))
        if w == "dupscreen":
            jobs += [(w, e, tuple(splits)) for e in encs]
        else:
            jobs += [(w, e, s) for e in encs for s in splits]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        futs = {pool.submit(run_job, w, e, s, args.out, opts): (w, e, s) for w, e, s in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
