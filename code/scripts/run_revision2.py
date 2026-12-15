"""Second-round review analyses (aggregate metrics only).

Part "ce" (one job per encoder, split and eraser): grouped cross-validated cross-entropy of an affine predictor
(multinomial logistic regression) against the intercept-only predictor, on named populations: the eraser's fitting
set, target half A and B of the equal-size test, gallery and later queries, all target images. This is the
convex-loss quantity of Proposition 2, estimated out of fold with folds grouped by partition unit.
Part "mlp" (one job per encoder and split): re-runs the original MLP probe of the main grid with the scikit-learn
early-stopping split recorded, and counts the original images and partition units on both sides of that split.

Splits, keys, erasers and target halves are identical to run_grid.py and run_revision.py.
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import sklearn.neural_network._multilayer_perceptron as mlpmod
from attrleak.core import ATTRS, OTHER, Leace, _balanced_resample, _scale, probe_mlp
from scripts.run_revision import _setup, _templates, gallery_split, in_scope, matched_def, unit_halves

ERAS = ("none", "leace", "leace_mA", "leace_gal", "leace_db")
CE_SEEDS = (0, 2, 3)          # the splits on which the equal-size fit matches DEF exactly
CS = (1e-4, 1e-3, 1e-2, 1e-1)  # candidate inverse penalties for the affine predictor


def _ce_sum(a_tr, y_tr, a_te, y_te, c: float) -> float:
    clf = LogisticRegression(C=c, max_iter=2000, tol=1e-4).fit(a_tr, y_tr)
    p = clf.predict_proba(a_te)[np.arange(len(y_te)), np.searchsorted(clf.classes_, y_te)]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).sum())


def _usable(y_tr, y_te, te):
    cls = np.unique(y_tr)
    return cls, te[np.isin(y_te, cls)]


def _choose_c(a, y, g, seed: int, cs=CS, n_inner: int = 3) -> float:
    """Penalty with the lowest inner grouped cross-validated cross-entropy."""
    n_inner = min(n_inner, len(np.unique(g)), int(np.unique(y, return_counts=True)[1].max()))
    if n_inner < 2:
        return cs[0]
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 1)
    score, n = np.zeros(len(cs)), 0
    for itr, ite in inner.split(a, y, g):
        cls, ite = _usable(y[itr], y[ite], ite)
        if len(cls) < 2 or len(ite) == 0:
            continue
        for j, c in enumerate(cs):
            score[j] += _ce_sum(a[itr], y[itr], a[ite], y[ite], c)
        n += len(ite)
    return cs[int(np.argmin(score))] if n else cs[0]


def cv_ce(f: np.ndarray, y: np.ndarray, g: np.ndarray, seed: int, n_splits: int = 5):
    """Out-of-fold cross-entropy (nats) of the best affine predictor, estimated by L2-penalised multinomial logistic
    regression with the penalty chosen by inner grouped cross-validation, and of the intercept-only predictor
    (training-fold class frequencies). Folds keep partition units together; test rows whose class is absent from the
    training folds are left out for both predictors."""
    a = _scale(f)[0]
    n_splits = min(n_splits, len(np.unique(g)), int(np.unique(y, return_counts=True)[1].max()))
    if n_splits < 2:
        return None
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    ce_aff = ce_con = 0.0
    n = 0
    chosen = []
    for tr, te in skf.split(a, y, g):
        cls, te = _usable(y[tr], y[te], te)
        if len(cls) < 2 or len(te) == 0:
            continue
        c = _choose_c(a[tr], y[tr], g[tr], seed)
        chosen.append(c)
        ce_aff += _ce_sum(a[tr], y[tr], a[te], y[te], c)
        cnt = np.array([(y[tr] == k).sum() for k in cls], dtype=float)
        ce_con += float(-np.log((cnt / cnt.sum())[np.searchsorted(cls, y[te])]).sum())
        n += len(te)
    if n == 0:
        return None
    return {"ce_aff": ce_aff / n, "ce_con": ce_con / n, "dce": (ce_con - ce_aff) / n, "n": n,
            "k": int(len(np.unique(y))), "folds": n_splits, "c_chosen": [float(c) for c in chosen]}


def part_ce(enc: str, seed_idx: int, era: str, base: dict) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, tg = sp["def"], sp["tgt"]
    src = c.labels["src"]
    gal, qry = gallery_split(c.ids, tg)
    tga, tgb = unit_halves(c.groups, src, tg, seed_idx)
    fits = {"leace": dd, "leace_mA": np.concatenate([matched_def(src, dd, tga, seed_idx), tga]),
            "leace_gal": np.concatenate([dd, gal]), "leace_db": np.concatenate([dd, tg])}
    pops = {"none": ("b",), "leace": ("fit", "b"), "leace_mA": ("fit", "a", "b"), "leace_gal": ("gal", "qry"),
            "leace_db": ("tgt",)}[era]
    rows_of = {"a": tga, "b": tgb, "gal": gal, "qry": qry, "tgt": tg, "fit": fits.get(era)}
    xe = x if era == "none" else Leace().fit(x[fits[era]], z[fits[era]]).transform(x)
    lines = []
    for a in ATTRS:
        y = c.labels[a]
        for pop in pops:
            rows = in_scope(rows_of[pop], y)
            if len(np.unique(y[rows])) < 2:
                continue
            res = cv_ce(xe[rows], y[rows], c.groups[rows], seed_idx)
            if res is not None:
                lines.append({"kind": "ce", **base, "erasure": era, "cfg": "raw", "attr": a, "pop": pop,
                              "n_rows": int(len(rows)), **res})
    return lines


def part_mlp(enc: str, seed_idx: int, base: dict) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    lines = []
    orig = mlpmod.train_test_split
    for cfg in ("raw", "rp256"):
        t = _templates(cfg, x, c, dd, seed_idx, p0)
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            rec = {}

            def spy(*arrays, **kw):
                res = orig(*arrays, np.arange(arrays[0].shape[0]), **kw)
                rec["fit"], rec["val"] = res[-2], res[-1]
                return res[:-2]
            mlpmod.train_test_split = spy
            try:
                ba = probe_mlp(t[tr], y[tr], t[te], y[te], seed_idx)["ba"]
            finally:
                mlpmod.train_test_split = orig
            idx = _balanced_resample(y[tr], np.random.default_rng(seed_idx))   # the resample inside probe_mlp
            fit_rows, val_rows = tr[idx[rec["fit"]]], tr[idx[rec["val"]]]
            shared_img = np.intersect1d(fit_rows, val_rows)
            shared_unit = np.intersect1d(c.groups[fit_rows], c.groups[val_rows])
            lines.append({"kind": "mlp_split", **base, "erasure": "none", "cfg": cfg, "attr": a, "mlp_ba": ba,
                          "n_val_rows": int(len(val_rows)),
                          "val_rows_with_copy": float(np.isin(val_rows, fit_rows).mean()),
                          "val_rows_unit_shared": float(np.isin(c.groups[val_rows], c.groups[fit_rows]).mean()),
                          "n_val_images": int(len(np.unique(val_rows))), "n_shared_images": int(len(shared_img)),
                          "n_val_units": int(len(np.unique(c.groups[val_rows]))),
                          "n_shared_units": int(len(shared_unit))})
    return lines


def run_job(enc: str, seed_idx: int, part: str, out: str) -> str:
    t0 = time.time()
    path = Path(out) / f"rev2_{enc}_s{seed_idx}_{part}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx} {part}: exists, skipped"
    base = {"enc": enc, "seed": seed_idx, "split_seed": 1000 + seed_idx, "part": part,
            "data_source": "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"}
    if part == "mlp":
        lines = part_mlp(enc, seed_idx, base)
    else:
        lines = part_ce(enc, seed_idx, part[len("ce_"):], base)
    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx} {part}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default="vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    encs = args.encoders.split(",")
    jobs = [(e, s, f"ce_{era}") for era in ("leace_db", "leace_mA", "leace", "leace_gal", "none")
            for s in CE_SEEDS for e in encs]
    jobs += [(e, s, "mlp") for s in range(5) for e in encs]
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
