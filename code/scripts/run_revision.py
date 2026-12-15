"""Revision analyses (aggregate metrics only). One job = (encoder, split, part).

Part "a": linear leakage on the unit-normalised copies that the search index stores; leakage on the identification
gallery (one image per finger) and on the later query images; a prospective eraser fitted on DEF plus the gallery
only; within- and cross-source verification; per-source support and recall with a six-source sensitivity analysis;
nearest-neighbour overlap before and after erasure; random-partition clustering nulls (image-level and
finger-blocked); partition units behind each label budget.
Part "b": equal-size eraser fits with and without target fingers (target units split into halves A and B); MLP probe
with grouped validation held out before oversampling, and a replication of the original split's overlap; device
within impression type and impression-type transfer to held-out devices.

Keys, splits and the unerased / DEF / DB pipelines are identical to run_grid.py, so results pair with the main grid.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from attrleak.core import (ATTRS, CONFIGS, OTHER, Leace, _balanced_resample, _scale, cluster_attack, eer_tar,
                           knn_indices, l2n, load_corpus, load_embeddings, make_templates, onehot, probe_knn,
                           probe_linear, split_groups, utility)

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"
SMALL_SOURCES = ("casia_ageing", "crossmatch", "uareu")
BUDGET_FRACS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
PARTS = ("a", "b")
CFGS = ("raw", "rp256")


# ----------------------------------------------------------------------------------------------------------------------
# Row sets
# ----------------------------------------------------------------------------------------------------------------------
def gallery_split(ids: np.ndarray, tg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The identification gallery of utility(): first TGT image of each finger in corpus order; the rest are queries."""
    first = {}
    for i in tg:                                   # tg is sorted ascending (np.flatnonzero)
        first.setdefault(ids[i], i)
    gal = np.array(sorted(first.values()), dtype=np.int64)
    return gal, np.setdiff1d(tg, gal)


def unit_halves(groups: np.ndarray, src: np.ndarray, tg: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split the TGT partition units of every source into halves A and B (a unit never crosses halves)."""
    rng = np.random.default_rng(60_000 + seed)
    a_units = []
    for s in np.unique(src[tg]):
        u = rng.permutation(np.unique(groups[tg][src[tg] == s]))
        a_units.extend(u[: len(u) // 2])
    in_a = np.isin(groups[tg], a_units)
    return tg[in_a], tg[~in_a]


def matched_def(src: np.ndarray, dd: np.ndarray, rows_in: np.ndarray, seed: int) -> np.ndarray:
    """DEF minus, in every source, as many random rows as `rows_in` adds: same size and source mix as DEF."""
    rng = np.random.default_rng(70_000 + seed)
    keep = []
    for s in np.unique(src[dd]):
        rows = dd[src[dd] == s]
        n_drop = min(int((src[rows_in] == s).sum()), len(rows) - 1)
        keep.append(rng.choice(rows, size=len(rows) - n_drop, replace=False))
    return np.sort(np.concatenate(keep))


def in_scope(rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    return rows[y[rows] != OTHER]


def ba_on(y_true: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true[mask], pred[mask])) if mask.any() else float("nan")


def max_cross_cov(xe: np.ndarray, z: np.ndarray) -> float:
    xc = xe - xe.mean(0)
    zc = z - z.mean(0)
    return float(np.abs(xc.T @ zc / len(xe)).max())


# ----------------------------------------------------------------------------------------------------------------------
# Verification split by impostor type
# ----------------------------------------------------------------------------------------------------------------------
def verification_by_source(t: np.ndarray, ids: np.ndarray, src: np.ndarray) -> dict:
    """Pooled, within-source and cross-source impostor statistics over all TGT pairs (cosine scores).

    Genuine pairs are within a source by construction. The common threshold is the pooled FMR = 0.1% threshold of
    eer_tar(); FMR within and across sources and TMR are reported at that threshold.
    """
    f = l2n(t).astype(np.float32)
    s = f @ f.T
    n = len(f)
    _, inv = np.unique(ids, return_inverse=True)
    names, sinv = np.unique(src, return_inverse=True)
    gen, gsrc, impw, iwsrc, impc = [], [], [], [], []
    for i in range(n - 1):
        row = s[i, i + 1:]
        g = inv[i + 1:] == inv[i]
        w = sinv[i + 1:] == sinv[i]
        gen.append(row[g])
        gsrc.append(np.full(int(g.sum()), sinv[i], dtype=np.int16))
        m = ~g & w
        impw.append(row[m])
        iwsrc.append(np.full(int(m.sum()), sinv[i], dtype=np.int16))
        impc.append(row[~w])
    gen, gsrc = np.concatenate(gen), np.concatenate(gsrc)
    impw, iwsrc, impc = np.concatenate(impw), np.concatenate(iwsrc), np.concatenate(impc)
    imp = np.sort(np.concatenate([impw, impc]))
    pooled = eer_tar(gen, imp)
    within = eer_tar(gen, impw)
    thr = imp[int(np.ceil((1 - 1e-3) * len(imp))) - 1]
    out = {"eer": pooled["eer"], "tar_fmr01": pooled["tar_fmr01"], "eer_w": within["eer"],
           "tar_fmr01_w": within["tar_fmr01"], "thr": float(thr), "tmr_thr": float(np.mean(gen > thr)),
           "fmr_w_thr": float(np.mean(impw > thr)), "fmr_c_thr": float(np.mean(impc > thr)),
           "n_gen": int(len(gen)), "n_imp_w": int(len(impw)), "n_imp_c": int(len(impc))}
    for j, nm in enumerate(names):
        gj, ij = gen[gsrc == j], impw[iwsrc == j]
        if len(gj) >= 200 and len(ij) >= 1000:
            r = eer_tar(gj, ij)
            out[f"eer_{nm}"] = r["eer"]
            out[f"tar_fmr01_{nm}"] = r["tar_fmr01"]
            out[f"ngen_{nm}"] = int(len(gj))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# MLP with grouped validation
# ----------------------------------------------------------------------------------------------------------------------
def grouped_val_mask(y: np.ndarray, g: np.ndarray, rng, frac: float = 0.15) -> np.ndarray:
    """Hold out whole partition units for validation.

    If every unit carries one class (e.g. source), a fraction of each class's units is held out, and classes with
    fewer than four units stay entirely in the fitting part. Otherwise a fraction of all units is held out, redrawn
    until every class keeps fitting rows.
    """
    units = np.unique(g)
    ncls = {u: len(np.unique(y[g == u])) for u in units}
    val_units = []
    if all(v == 1 for v in ncls.values()):
        for cl in np.unique(y):
            uc = rng.permutation(np.unique(g[y == cl]))
            if len(uc) >= 4:
                val_units.extend(uc[: int(round(frac * len(uc)))])
    else:
        for _ in range(20):
            cand = rng.permutation(units)[: int(round(frac * len(units)))]
            mask = np.isin(g, cand)
            if set(np.unique(y[~mask])) == set(np.unique(y)):
                val_units = list(cand)
                break
    return np.isin(g, val_units)


def probe_mlp_grouped(f_tr, y_tr, g_tr, f_te, y_te, seed: int, patience: int = 10, max_epochs: int = 300,
                      tol: float = 1e-4) -> dict:
    """Same network, penalty, optimiser and stopping rule as probe_mlp, but the validation units are removed before
    class-balanced oversampling, so no validation row (or partition unit) occurs among the fitting rows."""
    a, b = _scale(f_tr, f_te)
    rng = np.random.default_rng(seed)
    vmask = grouped_val_mask(y_tr, g_tr, rng)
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
            "n_val": int(vmask.sum()), "n_val_units": int(len(np.unique(g_tr[vmask])))}


def original_split_overlap(y: np.ndarray, g: np.ndarray, seed: int) -> dict:
    """Replicates probe_mlp's resampling and a stratified 15% validation split of the resampled rows."""
    idx = _balanced_resample(y, np.random.default_rng(seed))
    fit_i, val_i = train_test_split(idx, test_size=0.15, stratify=y[idx], random_state=seed)
    return {"val_dup_frac": float(np.isin(val_i, fit_i).mean()), "val_unit_frac": float(np.isin(g[val_i], g[fit_i]).mean())}


# ----------------------------------------------------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------------------------------------------------
def _setup(enc: str, seed_idx: int):
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = load_embeddings(enc)
    sp = split_groups(c, 1000 + seed_idx)
    x = l2n(e - e[sp["def"]].mean(0))
    z = np.hstack([onehot(c.labels[a])[0] for a in ATTRS])
    p0 = 384 if enc == "deepprint" else 512
    return c, sp, x, z, p0


def _templates(cfg: str, xe: np.ndarray, c, dd: np.ndarray, seed_idx: int, p0: int) -> np.ndarray:
    key_seed = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)     # the key of run_grid.py for this split
    return make_templates(cfg, xe, xe[dd], c.ids[dd], key_seed, p0)[0]


def _counts(c, rows: np.ndarray) -> dict:
    src = c.labels["src"]
    out = {}
    for s in np.unique(src):
        r = rows[src[rows] == s]
        out[s] = {"units": int(len(np.unique(c.groups[r]))), "fingers": int(len(np.unique(c.ids[r]))),
                  "images": int(len(r))}
    return out


def part_a(enc: str, seed_idx: int, base: dict) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    src = c.labels["src"]
    gal, qry = gallery_split(c.ids, tg)
    lines = []

    # ---- support: partitions, gallery and queries per source; scoped counts per attribute; label-budget units
    sup = {"kind": "support", **base,
           "per_source": {nm: _counts(c, r) for nm, r in (("def", dd), ("atk", atk), ("tgt", tg), ("gal", gal),
                                                           ("qry", qry))}}
    for a in ATTRS:
        y = c.labels[a]
        for nm, r in (("tgt", tg), ("gal", gal), ("qry", qry), ("atk", atk)):
            rr = in_scope(r, y)
            cls, cnt = np.unique(y[rr], return_counts=True)
            sup[f"{a}_{nm}"] = {"images": int(len(rr)), "fingers": int(len(np.unique(c.ids[rr]))),
                                "classes": {str(k): int(v) for k, v in zip(cls, cnt)}}
    nunits = {s: len(np.unique(c.groups[atk][src[atk] == s])) for s in np.unique(src[atk])}
    sup["budget_units"] = {str(f): int(sum(max(1, int(round(f * n))) for n in nunits.values()))
                           for f in BUDGET_FRACS}
    lines.append(sup)

    # ---- erasers: none, DEF (as run_grid), DB = DEF + all TGT (as run_grid), GAL = DEF + gallery (prospective)
    fits = {"none": None, "leace": dd, "leace_db": np.concatenate([dd, tg]), "leace_gal": np.concatenate([dd, gal])}
    xes = {}
    for era, rows in fits.items():
        if rows is None:
            xes[era] = x
            continue
        le = Leace().fit(x[rows], z[rows])
        xes[era] = le.transform(x)
        lines.append({"kind": "fit", **base, "erasure": era, "n_fit": int(len(rows)), "rank": int(le.rank),
                      "cov_gal": max_cross_cov(xes[era][gal], z[gal]),
                      "cov_qry": max_cross_cov(xes[era][qry], z[qry]),
                      "cov_tgt": max_cross_cov(xes[era][tg], z[tg])})
    xes["leace_src"] = Leace().fit(x[dd], onehot(src)[0][dd]).transform(x)

    small_groups = {s: np.unique(c.groups[tg][src[tg] == s]) for s in SMALL_SOURCES if (src[tg] == s).any()}
    for era in ("none", "leace", "leace_db", "leace_gal"):
        for cfg in CFGS:
            t = _templates(cfg, xes[era], c, dd, seed_idx, p0)
            tn = l2n(t)
            for a in ATTRS:
                y = c.labels[a]
                tr, te = in_scope(atk, y), in_scope(tg, y)
                is_gal = np.isin(te, gal)
                r = {"kind": "leak", **base, "erasure": era, "cfg": cfg, "attr": a,
                     "n_te": int(len(te)), "n_gal": int(is_gal.sum()), "k_gal": int(len(np.unique(y[te][is_gal])))}
                preds = {}
                for probe, fn in (("lin", lambda: probe_linear(t[tr], y[tr], t[te], y[te], return_pred=True)),
                                  ("linn", lambda: probe_linear(tn[tr], y[tr], tn[te], y[te], return_pred=True)),
                                  ("knn", lambda: probe_knn(t[tr], y[tr], t[te], y[te], return_pred=True))):
                    p = fn()["pred"]
                    preds[probe] = p
                    r[f"{probe}_all"] = ba_on(y[te], p, np.ones(len(te), bool))
                    r[f"{probe}_gal"] = ba_on(y[te], p, is_gal)
                    r[f"{probe}_qry"] = ba_on(y[te], p, ~is_gal)
                for nm, rows in (("all", te), ("gal", te[is_gal])):
                    if len(np.unique(y[rows])) < 2:
                        r[f"nmi_{nm}"] = r[f"ari_{nm}"] = float("nan")
                        continue
                    cl = cluster_attack(t[rows], y[rows], seed_idx)
                    r[f"nmi_{nm}"], r[f"ari_{nm}"] = cl["nmi"], cl["ari"]
                if a == "src":
                    for probe, p in preds.items():
                        for s in np.unique(y[te]):
                            m = y[te] == s
                            r[f"{probe}_rec_{s}"] = float(np.mean(p[m] == s))
                        # influence of each target subject of the two-subject sources: BA without that subject
                        for s, gs in small_groups.items():
                            for j, gname in enumerate(gs):
                                keep = c.groups[te] != gname
                                r[f"{probe}_omit_{s}_{j}"] = ba_on(y[te], p, keep)
                                r[f"{probe}_subjrec_{s}_{j}"] = float(np.mean(p[~keep] == s))
                lines.append(r)
            if era in ("none", "leace", "leace_db"):     # six-source sensitivity (two-subject sources removed)
                y = src
                tr6 = atk[~np.isin(src[atk], SMALL_SOURCES)]
                te6 = tg[~np.isin(src[tg], SMALL_SOURCES)]
                lines.append({"kind": "six_source", **base, "erasure": era, "cfg": cfg,
                              "k": int(len(np.unique(y[te6]))),
                              "lin": probe_linear(t[tr6], y[tr6], t[te6], y[te6])["ba"],
                              "knn": probe_knn(t[tr6], y[tr6], t[te6], y[te6])["ba"]})
            # verification by impostor type and (for the prospective fit) identification on the gallery
            lines.append({"kind": "verif", **base, "erasure": era, "cfg": cfg,
                          **verification_by_source(t[tg], c.ids[tg], src[tg])})
            if era == "leace_gal":
                lines.append({"kind": "utility", **base, "erasure": era, "cfg": cfg,
                              **utility(t[tg], c.ids[tg], False)})
    lines.append({"kind": "verif", **base, "erasure": "leace_src", "cfg": "raw",
                  **verification_by_source(xes["leace_src"][tg], c.ids[tg], src[tg])})

    # ---- neighbour overlap: the 15 ATK neighbours of every TGT row, unerased raw vs each other pipeline
    for a in ATTRS:
        y = c.labels[a]
        tr, te = in_scope(atk, y), in_scope(tg, y)
        ref = knn_indices(x[tr], x[te])
        for era, cfg in (("leace", "raw"), ("leace_db", "raw"), ("none", "rp256"), ("leace_db", "rp256")):
            t = _templates(cfg, xes[era], c, dd, seed_idx, p0)
            nn = knn_indices(t[tr], t[te])
            ov = np.mean([len(np.intersect1d(u, v, assume_unique=True)) for u, v in zip(ref, nn)]) / ref.shape[1]
            # agreement of the neighbours' labels (class histogram overlap), which is what the probe votes on
            ly0, ly1 = y[tr][ref], y[tr][nn]
            lab_ov = np.mean([sum(min((r0 == k).sum(), (r1 == k).sum()) for k in np.unique(r0)) / ref.shape[1]
                              for r0, r1 in zip(ly0, ly1)])
            lines.append({"kind": "nn_overlap", **base, "attr": a, "erasure": era, "cfg": cfg,
                          "overlap": float(ov), "label_overlap": float(lab_ov)})

    # ---- random-partition clustering nulls: image-level and finger-blocked (impressions of a finger together)
    rng = np.random.default_rng(80_000 + seed_idx)
    for a in ATTRS:
        y = c.labels[a]
        te = in_scope(tg, y)
        k = len(np.unique(y[te]))
        _, finv = np.unique(c.ids[te], return_inverse=True)
        res = {"img": [], "fing": []}
        for _ in range(50):
            res["img"].append(normalized_mutual_info_score(y[te], rng.integers(0, k, len(te))))
            res["fing"].append(normalized_mutual_info_score(y[te], rng.integers(0, k, finv.max() + 1)[finv]))
        lines.append({"kind": "nmi_null", **base, "attr": a, "k": k,
                      **{f"nmi_{nm}_mean": float(np.mean(v)) for nm, v in res.items()},
                      **{f"nmi_{nm}_p95": float(np.quantile(v, 0.95)) for nm, v in res.items()}})
    return lines


def part_b(enc: str, seed_idx: int, base: dict) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    src = c.labels["src"]
    lines = []

    # ---- equal-size fits: target half A inside the fit (replacing DEF rows of the same sources) vs DEF only
    tga, tgb = unit_halves(c.groups, src, tg, seed_idx)
    dsub = matched_def(src, dd, tga, seed_idx)
    fits = {"leace": dd, "leace_mA": np.concatenate([dsub, tga]), "leace_dbA": np.concatenate([dd, tga])}
    lines.append({"kind": "halves", **base, "n_tga": int(len(tga)), "n_tgb": int(len(tgb)),
                  "n_fit": {k: int(len(v)) for k, v in fits.items()},
                  "fingers_a": int(len(np.unique(c.ids[tga]))), "fingers_b": int(len(np.unique(c.ids[tgb])))})
    for era, rows in fits.items():
        le = Leace().fit(x[rows], z[rows])
        xe = le.transform(x)
        cov = {"cov_fit": max_cross_cov(xe[rows], z[rows]), "cov_a": max_cross_cov(xe[tga], z[tga]),
               "cov_b": max_cross_cov(xe[tgb], z[tgb])}
        for cfg in CFGS:
            t = _templates(cfg, xe, c, dd, seed_idx, p0)
            for a in ATTRS:
                y = c.labels[a]
                tr, te = in_scope(atk, y), in_scope(tg, y)
                in_a = np.isin(te, tga)
                r = {"kind": "halves_leak", **base, "erasure": era, "cfg": cfg, "attr": a, **cov}
                for probe, fn in (("lin", probe_linear), ("knn", probe_knn)):
                    p = fn(t[tr], y[tr], t[te], y[te], return_pred=True)["pred"]
                    r[f"{probe}_a"] = ba_on(y[te], p, in_a)
                    r[f"{probe}_b"] = ba_on(y[te], p, ~in_a)
                lines.append(r)

    # ---- MLP with grouped validation (unerased and DB-fitted pipelines, raw and RP-256)
    xdb = Leace().fit(x[np.concatenate([dd, tg])], z[np.concatenate([dd, tg])]).transform(x)
    for a in ATTRS:
        y = c.labels[a]
        tr = in_scope(atk, y)
        lines.append({"kind": "mlp_overlap", **base, "attr": a, **original_split_overlap(y[tr], c.groups[tr], seed_idx)})
    for era, xe in (("none", x), ("leace_db", xdb)):
        for cfg in CFGS:
            t = _templates(cfg, xe, c, dd, seed_idx, p0)
            for a in ATTRS:
                y = c.labels[a]
                tr, te = in_scope(atk, y), in_scope(tg, y)
                lines.append({"kind": "mlp_grouped", **base, "erasure": era, "cfg": cfg, "attr": a,
                              **probe_mlp_grouped(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx)})

    # ---- device within impression type (SD302) and impression-type transfer to held-out devices (raw, unerased)
    dev, imp = c.labels["dev"], c.labels["imp"]
    sd = np.flatnonzero(src == "sd302")
    cross = {}
    for d in np.unique(dev[sd]):
        ty, cnt = np.unique(imp[sd][dev[sd] == d], return_counts=True)
        cross[str(d)] = {str(k): int(v) for k, v in zip(ty, cnt)}
    lines.append({"kind": "dev_crosswalk", **base, "crosswalk": cross})
    for ty in np.unique(imp[sd]):
        tr = atk[(src[atk] == "sd302") & (imp[atk] == ty)]
        te = tg[(src[tg] == "sd302") & (imp[tg] == ty)]
        kd = np.intersect1d(np.unique(dev[tr]), np.unique(dev[te]))
        if len(kd) < 2 or len(tr) <= 15:
            continue
        tr, te = tr[np.isin(dev[tr], kd)], te[np.isin(dev[te], kd)]
        lines.append({"kind": "dev_within_type", **base, "imp": str(ty), "k": int(len(kd)),
                      "n_tr": int(len(tr)), "n_te": int(len(te)),
                      "lin": probe_linear(x[tr], dev[tr], x[te], dev[te])["ba"],
                      "knn": probe_knn(x[tr], dev[tr], x[te], dev[te])["ba"]})
    # a device qualifies when another device records one of its impression types, so its type stays learnable
    types_of = {d: set(cross[d]) for d in cross}
    multi = [d for d in types_of if any(types_of[d] & types_of[e] for e in types_of if e != d)]
    nist_tr, nist_te = in_scope(atk, imp), in_scope(tg, imp)
    seen = {p: fn(x[nist_tr], imp[nist_tr], x[nist_te], imp[nist_te], return_pred=True)["pred"]
            for p, fn in (("lin", probe_linear), ("knn", probe_knn))}
    for d in multi:
        pos = np.flatnonzero(dev[nist_te] == d)
        if len(pos) == 0:
            continue
        te = nist_te[pos]
        tr = nist_tr[dev[nist_tr] != d]
        r = {"kind": "imp_transfer", **base, "device": d, "n_te": int(len(te))}
        for p, fn in (("lin", probe_linear), ("knn", probe_knn)):
            ph = fn(x[tr], imp[tr], x[te], imp[te], return_pred=True)["pred"]
            r[f"{p}_heldout"] = float(np.mean(ph == imp[te]))
            r[f"{p}_seen"] = float(np.mean(seen[p][pos] == imp[te]))
        lines.append(r)
    return lines


def run_job(enc: str, seed_idx: int, part: str, out: str) -> str:
    t0 = time.time()
    path = Path(out) / f"rev_{enc}_s{seed_idx}_{part}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx} {part}: exists, skipped"
    base = {"enc": enc, "seed": seed_idx, "split_seed": 1000 + seed_idx, "part": part,
            "data_source": "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"}
    lines = (part_a if part == "a" else part_b)(enc, seed_idx, base)
    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx} {part}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default="vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--parts", default="a,b")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    jobs = [(e, s, p) for p in args.parts.split(",") for s in range(args.seeds) for e in args.encoders.split(",")]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = {pool.submit(run_job, e, s, p, args.out): (e, s, p) for e, s, p in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
