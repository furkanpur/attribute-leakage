"""Class imbalance (R3-8), probe hyperparameters (R3-17) and CPU cost (R3-19) on the splits, keys and erasers of
run_grid.py. Writes JSON lines of aggregate metrics only.

--what imbalance  one job = (encoder, split). On raw and RP-256 templates and after joint LEACE fitted on DEF or on
                  DEF + all targets (DB) before RP-256:
                  (i)   linear and grouped-MLP probes with and without class weighting / class-balanced
                        oversampling, and the k-NN vote with and without division by the class prior;
                  (ii)  the three probes trained on a class-balanced subset of the attacker's rows;
                  (iii) joint LEACE fitted on a source-balanced DEF subset (whole units) or on DEF with equal source
                        weights, then RP-256; INLP for the source fitted on full DEF and on the balanced DEF subset
                        (splits 0 and 1 only);
                  (iv)  per-class recall of the linear and k-NN probes on RP-256 templates, with class sizes.
--what hyper      one job = (encoder, split). Grouped 3-fold cross-validation on the attacker's own rows (partition
                  units never cross folds) selects C of the linear probe, k of the k-NN probe and width x penalty of
                  the grouped MLP (MLP: source and device code, raw and RP-256 only); the selected value is refit on
                  all attacker rows and evaluated on the targets, next to the default.
--what timing     one job = (encoder, split 0), single thread, median of three repeats per operation.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from attrleak.core import (ATTRS, CONFIGS, Inlp, Leace, cluster_attack, l2n, load_corpus, load_embeddings,
                           make_templates, onehot, probe_knn, probe_linear, split_groups)
from attrleak.extra_a import (WeightedLeace, balanced_subset, class_counts, equal_class_weights, grouped_folds,
                              random_subset,
                              knn, knn_from_neighbours, linear, max_cross_cov, mlp_grouped, per_class_recall,
                              select, sorted_neighbours)
from scripts.run_revision import in_scope, probe_mlp_grouped

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"
DATA_SOURCE = "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"
ENCODERS = ("fingervit", "vitl", "vitb", "ctrlvit", "deepprint")      # largest first
STATES = (("none", "raw"), ("none", "rp256"), ("leace", "rp256"), ("leace_db", "rp256"))
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
K_GRID = (1, 5, 15, 31, 63)
MLP_GRID = tuple((w, a) for w in (128, 256, 512) for a in (1e-4, 1e-3, 1e-2))
MLP_ATTRS = ("src", "dev")
MLP_STATES = (("none", "raw"), ("none", "rp256"))
N_FOLDS = 3
INLP_SPLITS = (0, 1)
INLP_TS = (8, 32)
REPEATS = 3
PREFIX = {"imbalance": "imb", "hyper": "hyp", "timing": "tim"}


def _setup(enc: str, seed_idx: int):
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = load_embeddings(enc)
    sp = split_groups(c, 1000 + seed_idx)
    x = l2n(e - e[sp["def"]].mean(0))
    z = np.hstack([onehot(c.labels[a])[0] for a in ATTRS])
    p0 = 384 if enc == "deepprint" else 512
    return c, sp, x, z, p0


def _erased(x: np.ndarray, z: np.ndarray, sp: dict) -> dict:
    """The three erasure states of run_grid.py (no erasure, joint LEACE on DEF, joint LEACE on DEF + TGT)."""
    dd, tg = sp["def"], sp["tgt"]
    db = np.concatenate([dd, tg])
    return {"none": x, "leace": Leace().fit(x[dd], z[dd]).transform(x),
            "leace_db": Leace().fit(x[db], z[db]).transform(x)}


def _templates(cfg: str, xe: np.ndarray, c, dd: np.ndarray, seed_idx: int, p0: int):
    key_seed = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)     # the key of run_grid.py for this split
    return make_templates(cfg, xe, xe[dd], c.ids[dd], key_seed, p0)[0], key_seed


def _base(enc: str, seed_idx: int, sp: dict, x: np.ndarray) -> dict:
    return {"enc": enc, "seed": seed_idx, "split_seed": 1000 + seed_idx, "dim": int(x.shape[1]),
            "n_def": int(len(sp["def"])), "n_atk": int(len(sp["atk"])), "n_tgt": int(len(sp["tgt"])),
            "data_source": DATA_SOURCE}


def balanced_def(c, dd: np.ndarray, seed_idx: int) -> np.ndarray:
    """Source-balanced DEF subset: whole units per source, each source cut to the smallest source's image count."""
    pos, _ = balanced_subset(c.labels["src"][dd], c.groups[dd], np.random.default_rng(20_000 + seed_idx))
    return dd[pos]


# ----------------------------------------------------------------------------------------------------------------------
# (1) class imbalance
# ----------------------------------------------------------------------------------------------------------------------
def _size_control(t, y, g, tr, te, n, mode, seed_idx, a) -> dict:
    """The probes on a random attacker subset of the balanced subset's size, ignoring the classes: separates the
    effect of balancing from that of the smaller training set (rare classes, e.g. SD302 device P, shrink it most)."""
    rng = np.random.default_rng(20_000 + 100 * seed_idx + ATTRS.index(a))
    trr = tr[random_subset(y[tr], g[tr], n, mode, rng)]
    return {"n_rand": int(len(trr)), "k_rand": int(len(np.unique(y[trr]))),
            "rand_lin": float(probe_linear(t[trr], y[trr], t[te], y[te])["ba"]),
            "rand_knn": knn(t[trr], y[trr], t[te], y[te], k=15)["ba"],
            "rand_mlp": float(probe_mlp_grouped(t[trr], y[trr], g[trr], t[te], y[te], seed_idx)["ba"])}


def job_imbalance(enc: str, seed_idx: int) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    erased = _erased(x, z, sp)
    lines = []
    for era, cfg in STATES:
        t, ks = _templates(cfg, erased[era], c, dd, seed_idx, p0)
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            g = c.groups
            lb = probe_linear(t[tr], y[tr], t[te], y[te], return_pred=True)
            kp = probe_knn(t[tr], y[tr], t[te], y[te], return_pred=True)
            mb = probe_mlp_grouped(t[tr], y[tr], g[tr], t[te], y[te], seed_idx)
            rec = {**base, "kind": "imb_weight", "erasure": era, "cfg": cfg, "key_seed": ks, "attr": a,
                   "n_train": int(len(tr)), "n_test": int(len(te)), "k_train": int(len(np.unique(y[tr]))),
                   "lin_bal": float(lb["ba"]),
                   "lin_unbal": linear(t[tr], y[tr], t[te], y[te], balanced=False)["ba"],
                   "knn_prior": float(kp["ba"]),
                   "knn_noprior": knn(t[tr], y[tr], t[te], y[te], prior=False)["ba"],
                   "mlp_bal": float(mb["ba"]),
                   "mlp_unbal": mlp_grouped(t[tr], y[tr], g[tr], t[te], y[te], seed_idx, balance=False)["ba"]}
            lines.append(rec)
            pos, mode = balanced_subset(y[tr], g[tr], np.random.default_rng(10_000 + 100 * seed_idx
                                                                             + ATTRS.index(a)))
            trs = tr[pos]
            cnt = class_counts(y[trs])
            lines.append({**base, "kind": "imb_sub", "erasure": era, "cfg": cfg, "key_seed": ks, "attr": a,
                          "balance_mode": mode, "n_sub": int(len(trs)), "n_train": int(len(tr)),
                          "min_class": min(cnt.values()), "max_class": max(cnt.values()),
                          "lin": float(probe_linear(t[trs], y[trs], t[te], y[te])["ba"]),
                          "knn": knn(t[trs], y[trs], t[te], y[te], k=15)["ba"],
                          "mlp": float(probe_mlp_grouped(t[trs], y[trs], g[trs], t[te], y[te], seed_idx)["ba"]),
                          **_size_control(t, y, g, tr, te, len(trs), mode, seed_idx, a)})
            if cfg == "rp256":
                n_atk, n_tgt = class_counts(y[tr]), class_counts(y[te])
                rl, rk = per_class_recall(y[te], lb["pred"]), per_class_recall(y[te], kp["pred"])
                for cl in sorted(n_tgt):
                    lines.append({**base, "kind": "imb_recall", "erasure": era, "cfg": cfg, "attr": a, "cls": cl,
                                  "n_atk": n_atk.get(cl, 0), "n_tgt": n_tgt[cl], "rec_lin": rl[cl],
                                  "rec_knn": rk[cl]})
    # (iii) joint LEACE fitted on a source-balanced DEF subset, or on DEF with equal source weights
    dsub = balanced_def(c, dd, seed_idx)
    w = equal_class_weights(c.labels["src"][dd])
    fits = {"leace_defsub": (lambda: Leace().fit(x[dsub], z[dsub]), dsub, None),
            "leace_defw": (lambda: WeightedLeace().fit(x[dd], z[dd], w), dd, w)}
    for name, (make, rows, wt) in fits.items():
        er = make()
        xe = er.transform(x)
        t, ks = _templates("rp256", xe, c, dd, seed_idx, p0)
        src_counts = class_counts(c.labels["src"][rows])
        lines.append({**base, "kind": "imb_deffit", "erasure": name, "rank": int(er.rank), "n_fit": int(len(rows)),
                      "fit_min_source": min(src_counts.values()), "fit_max_source": max(src_counts.values()),
                      "cov_after_fit": max_cross_cov(xe[rows], z[rows], wt)})
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            lines.append({**base, "kind": "imb_defbal", "erasure": name, "cfg": "rp256", "key_seed": ks, "attr": a,
                          "lin": float(probe_linear(t[tr], y[tr], t[te], y[te])["ba"]),
                          "knn": float(probe_knn(t[tr], y[tr], t[te], y[te])["ba"]),
                          "mlp": float(probe_mlp_grouped(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx)["ba"])})
    if seed_idx in INLP_SPLITS:
        y = c.labels["src"]
        for name, rows in (("def", dd), ("def_sub", dsub)):
            inlp = Inlp(max(INLP_TS), seed=seed_idx, tol=1e-4, max_iter=1000).fit(x[rows], y[rows], record=INLP_TS)
            for ts in INLP_TS:
                xs = inlp.transform_at(x, ts)
                tr, te = in_scope(atk, y), in_scope(tg, y)
                lines.append({**base, "kind": "imb_inlp", "fit": name, "iters": ts, "attr": "src", "cfg": "raw",
                              "n_fit": int(len(rows)), "dims_removed": int(inlp.snapshots[ts].shape[1]),
                              "lin": float(probe_linear(xs[tr], y[tr], xs[te], y[te])["ba"]),
                              "knn": float(probe_knn(xs[tr], y[tr], xs[te], y[te])["ba"])})
    return lines


# ----------------------------------------------------------------------------------------------------------------------
# (2) hyperparameters tuned on the attacker's own rows
# ----------------------------------------------------------------------------------------------------------------------
def _cv_linear(f, y, folds) -> dict:
    return {cv: float(np.mean([linear(f[a], y[a], f[b], y[b], c=cv)["ba"] for a, b in folds])) for cv in C_GRID}


def _cv_knn(f, y, folds) -> dict:
    scores = {k: [] for k in K_GRID}
    for a, b in folds:
        kmax = min(max(K_GRID), len(a) - 1)
        nn = sorted_neighbours(f[a], f[b], kmax)
        for k in K_GRID:
            p = knn_from_neighbours(nn, y[a], min(k, kmax), prior=True)
            scores[k].append(float(np.mean([np.mean(p[y[b] == cl] == cl) for cl in np.unique(y[b])])))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def _cv_mlp(f, y, g, folds, seed) -> dict:
    return {wa: float(np.mean([mlp_grouped(f[a], y[a], g[a], f[b], y[b], seed, hidden=wa[0], alpha=wa[1])["ba"]
                               for a, b in folds])) for wa in MLP_GRID}


def job_hyper(enc: str, seed_idx: int) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    erased = _erased(x, z, sp)
    lines = []
    for era, cfg in STATES:
        t, ks = _templates(cfg, erased[era], c, dd, seed_idx, p0)
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            ftr, ytr, gtr = t[tr], y[tr], c.groups[tr]
            folds = grouped_folds(ytr, gtr, N_FOLDS, seed=30_000 + 100 * seed_idx + ATTRS.index(a))
            common = {**base, "kind": "hyp", "erasure": era, "cfg": cfg, "key_seed": ks, "attr": a,
                      "n_train": int(len(tr)), "n_test": int(len(te)), "n_folds": len(folds),
                      "n_units": int(len(np.unique(gtr)))}
            if not folds:
                continue
            # linear probe: C
            sc = _cv_linear(ftr, ytr, folds)
            sel = select(sc, 1.0)
            ba0 = float(probe_linear(ftr, ytr, t[te], y[te])["ba"])
            ba1 = ba0 if sel == 1.0 else linear(ftr, ytr, t[te], y[te], c=sel)["ba"]
            lines.append({**common, "probe": "lin", "default": 1.0, "selected": sel, "ba_default": ba0,
                          "ba_tuned": ba1, "cv": {str(k): v for k, v in sc.items()}})
            # k-NN probe: k
            sc = _cv_knn(ftr, ytr, folds)
            sel = select(sc, 15)
            ba0 = float(probe_knn(ftr, ytr, t[te], y[te])["ba"])
            ba1 = ba0 if sel == 15 else knn(ftr, ytr, t[te], y[te], k=sel)["ba"]
            lines.append({**common, "probe": "knn", "default": 15, "selected": int(sel), "ba_default": ba0,
                          "ba_tuned": ba1, "cv": {str(k): v for k, v in sc.items()}})
            # grouped MLP: width x penalty (source and device code, raw and RP-256 only, to bound the cost)
            if (era, cfg) in MLP_STATES and a in MLP_ATTRS:
                sc = _cv_mlp(ftr, ytr, gtr, folds, seed_idx)
                sel = select(sc, (256, 1e-3))
                ba0 = float(probe_mlp_grouped(ftr, ytr, gtr, t[te], y[te], seed_idx)["ba"])
                ba1 = ba0 if sel == (256, 1e-3) else mlp_grouped(ftr, ytr, gtr, t[te], y[te], seed_idx,
                                                                 hidden=sel[0], alpha=sel[1])["ba"]
                lines.append({**common, "probe": "mlp", "default": "256/0.001", "selected": f"{sel[0]}/{sel[1]:g}",
                              "ba_default": ba0, "ba_tuned": ba1, "cv": {f"{k[0]}/{k[1]:g}": v for k, v in sc.items()},
                              "mlp_grid_scope": "attributes src, dev; templates raw, rp256 without erasure"})
    return lines


# ----------------------------------------------------------------------------------------------------------------------
# (3) CPU cost
# ----------------------------------------------------------------------------------------------------------------------
def _time(fn):
    out, ts = None, []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, ts


def job_timing(enc: str, seed_idx: int) -> list:
    import faiss
    from threadpoolctl import threadpool_limits
    faiss.omp_set_num_threads(1)
    t0 = time.perf_counter()
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    t_load = time.perf_counter() - t0
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    lines = []

    def rec(op, ts, n, **kw):
        lines.append({**base, "kind": "timing", "op": op, "seconds_median": float(np.median(ts)),
                      "seconds_all": [float(v) for v in ts], "n_rows": int(n), **kw})

    with threadpool_limits(1):
        er, ts = _time(lambda: Leace().fit(x[dd], z[dd]))
        rec("leace_fit", ts, len(dd))
        xe, ts = _time(lambda: er.transform(x))
        rec("leace_apply", ts, len(x))
        y = c.labels["src"]
        _, ts = _time(lambda: Inlp(4, seed=seed_idx, tol=1e-4, max_iter=1000).fit(x[dd], y[dd], record=(4,)))
        rec("inlp_iteration", [v / 4 for v in ts], len(dd), iterations_timed=4)
        for cfg in ("rp256", "bh512"):
            ks = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)
            (tt, _), ts = _time(lambda: make_templates(cfg, x, x[dd], c.ids[dd], ks, p0))
            rec(f"{cfg}_transform", ts, len(x))
        t = make_templates("rp256", x, x[dd], c.ids[dd], 7_000_000 + 1000 * seed_idx + CONFIGS.index("rp256"),
                           p0)[0]
        tr, te = in_scope(atk, y), in_scope(tg, y)
        from attrleak.core import _scale
        from sklearn.linear_model import LogisticRegression
        a_, b_ = _scale(t[tr], t[te])
        clf, ts = _time(lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000,
                                                   tol=1e-4).fit(a_, y[tr]))
        rec("linear_fit", ts, len(tr), cfg="rp256", attr="src")
        _, ts = _time(lambda: clf.predict(b_))
        rec("linear_predict", ts, len(te), cfg="rp256", attr="src")
        m, ts = _time(lambda: mlp_grouped(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx, return_model=True))
        rec("mlp_fit", ts, len(tr), cfg="rp256", attr="src", epochs=int(m["epochs"]))
        _, ts = _time(lambda: m["model"].predict(m["test_input"]))
        rec("mlp_predict", ts, len(te), cfg="rp256", attr="src")
        _, ts = _time(lambda: probe_knn(t[tr], y[tr], t[te], y[te]))
        rec("knn_predict", ts, len(te), cfg="rp256", attr="src", k=15)
        _, ts = _time(lambda: cluster_attack(t[te], y[te], seed_idx))
        rec("kmeans", ts, len(te), cfg="rp256", attr="src", n_init=4, clusters=int(len(np.unique(y[te]))))
        # 1:N search index of utility(): first target image of each finger enrolled, the others query
        ids = c.ids[tg]
        first = {}
        for i, k in enumerate(ids):
            first.setdefault(k, i)
        gal = np.array(sorted(first.values()))
        prb = np.setdiff1d(np.arange(len(ids)), gal)
        f = l2n(t[tg]).astype(np.float32)

        def build_real():
            idx = faiss.IndexHNSWFlat(f.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
            idx.add(f[gal])
            return idx
        idx, ts = _time(build_real)
        rec("hnsw_build_rp256", ts, len(gal), M=16, ef_construction=200)
        idx.hnsw.efSearch = 100
        _, ts = _time(lambda: idx.search(f[prb], 10))
        rec("hnsw_query_rp256", ts, len(prb), M=16, ef_search=100, per_query_ms=float(np.median(ts)) / len(prb) * 1e3)
        tb = make_templates("bh512", x, x[dd], c.ids[dd], 7_000_000 + 1000 * seed_idx + CONFIGS.index("bh512"),
                            p0)[0][tg]
        bits = np.packbits(tb > 0, axis=1)

        def build_bin():
            ib = faiss.IndexBinaryHNSW(bits.shape[1] * 8, 16)
            ib.hnsw.efConstruction = 200
            ib.add(bits[gal])
            return ib
        ib, ts = _time(build_bin)
        rec("hnsw_build_bh512", ts, len(gal), M=16, ef_construction=200)
        ib.hnsw.efSearch = 100
        _, ts = _time(lambda: ib.search(bits[prb], 10))
        rec("hnsw_query_bh512", ts, len(prb), M=16, ef_search=100, per_query_ms=float(np.median(ts)) / len(prb) * 1e3)
    import sklearn
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lines.append({**base, "kind": "timing_meta", "load_seconds": float(t_load), "threads": 1, "repeats": REPEATS,
                  "peak_rss_mb": float(maxrss / 1024 if platform.system() == "Linux" else maxrss / 2 ** 20),
                  "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
                  "numpy": np.__version__, "sklearn": sklearn.__version__, "faiss": faiss.__version__,
                  "n_gal": int(len(gal)), "n_probe": int(len(prb))})
    return lines


JOBS = {"imbalance": job_imbalance, "hyper": job_hyper, "timing": job_timing}


def run_job(what: str, enc: str, seed_idx: int, out: str) -> str:
    path = Path(out) / f"{PREFIX[what]}_{enc}_s{seed_idx}.jsonl"
    if path.exists():
        return f"{what} {enc} s{seed_idx}: exists, skipped"
    t0 = time.time()
    lines = JOBS[what](enc, seed_idx)
    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
        ln["what"] = what
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    tmp.rename(path)
    return f"{what} {enc} s{seed_idx}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=sorted(JOBS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--splits", default=None, help="comma-separated split indices (default 0-4; timing: 0)")
    ap.add_argument("--workers", type=int, default=25)
    args = ap.parse_args()
    splits = [int(s) for s in (args.splits or ("0" if args.what == "timing" else "0,1,2,3,4")).split(",")]
    jobs = [(e, s) for e in args.encoders.split(",") for s in splits]
    if args.what == "timing" and args.workers != 1:
        print("timing: forcing --workers 1 so that the measurements do not compete", flush=True)
        args.workers = 1
    Path(args.out).mkdir(parents=True, exist_ok=True)
    kw = {"max_tasks_per_child": 1} if args.what == "timing" else {}   # one process per job: ru_maxrss is per job
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), **kw) as pool:
        futs = {pool.submit(run_job, args.what, e, s, args.out): (e, s) for e, s in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {args.what} {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
