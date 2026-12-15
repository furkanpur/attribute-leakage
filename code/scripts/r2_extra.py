"""Second-round revision checks (fit size, balanced INLP on every split, near-duplicate sensitivity).
Same splits, keys, centring and probes as run_grid.py / run_imbalance_hyper.py. Writes JSON lines of aggregate metrics
only; no image-level list leaves the job.

--what fitsize   one job = (encoder, split). Joint LEACE fitted on whole development units only, then RP-256:
                 all of DEF; random unit subsets with 50%, 25% and 10% of the DEF images; a random unit subset with as
                 many images as the source-balanced DEF subset of run_imbalance_hyper.py ('defrand', the size control
                 of that subset); and the source-balanced subset itself ('defsub', recomputed for pairing). Linear,
                 grouped-MLP and k-NN probes of A1 on the target fingers (never fitted); EER, TMR at FMR 0.1% and
                 Rank-1 of the erased templates on the target fingers.
--what inlpbal   one job = (encoder, split). INLP for the source fitted on DEF and on the source-balanced DEF subset,
                 8 and 32 iterations, raw embeddings (the run_imbalance_hyper.py block, which ran on splits 0 and 1;
                 run here on the remaining splits so that all five are covered).
--what dupsens   one job = (encoder, split). The near-duplicate / cross-source identity screen of run_extra2.py
                 (ctrl-vit cosine, FMR 1e-5 threshold of the within-source impostor scores) is recomputed in memory.
                 Target images with a screened partner among the attacker's images are dropped ('excl_tgt'), or both
                 members of such pairs ('excl_both'); linear and k-NN probes of A1 on raw and RP-256 templates without
                 erasure, with per-source recall of the source probes.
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

from attrleak.core import ATTRS, OTHER, Inlp, Leace, l2n, load_embeddings, probe_knn, probe_linear, utility
from attrleak.extra_a import class_counts, per_class_recall, random_subset
from attrleak.extra_b import dup_screen
from scripts.run_imbalance_hyper import INLP_TS, _base, _setup, _templates, balanced_def
from scripts.run_revision import in_scope, probe_mlp_grouped

ENCODERS = ("fingervit", "vitl", "vitb", "ctrlvit", "deepprint")      # largest first
FRACTIONS = (0.5, 0.25, 0.1)
SCREEN_ENC = "ctrlvit"
SCREEN_FMR = 1e-5
PREFIX = {"fitsize": "fs", "inlpbal": "ib", "dupsens": "ds"}


def _fit_rows(c, dd: np.ndarray, seed_idx: int) -> dict:
    """Row sets of the development fits: whole units only, drawn independently of the attributes."""
    src, g = c.labels["src"][dd], c.groups[dd]
    dsub = balanced_def(c, dd, seed_idx)
    rows = {"def": dd}
    for k, f in enumerate(FRACTIONS):
        rng = np.random.default_rng(40_000 + 100 * seed_idx + k)
        rows[f"def{int(round(100 * f))}"] = dd[random_subset(src, g, int(round(f * len(dd))), "units", rng)]
    rows["defrand"] = dd[random_subset(src, g, len(dsub), "units", np.random.default_rng(41_000 + seed_idx))]
    rows["defsub"] = dsub
    return rows


def job_fitsize(enc: str, seed_idx: int) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    lines = []
    for name, rows in _fit_rows(c, dd, seed_idx).items():
        er = Leace().fit(x[rows], z[rows])
        t, ks = _templates("rp256", er.transform(x), c, dd, seed_idx, p0)
        sc = class_counts(c.labels["src"][rows])
        u = utility(t[tg], c.ids[tg], False, hnsw=False)     # identity utility of the erased RP-256 templates
        lines.append({**base, "kind": "fs_fit", "fit": name, "rank": int(er.rank), "n_fit": int(len(rows)),
                      "eer": float(u["eer"]), "tar_fmr01": float(u["tar_fmr01"]), "rank1": float(u["rank1"]),
                      "n_units": int(len(np.unique(c.groups[rows]))), "frac_def": float(len(rows) / len(dd)),
                      "n_sources": len(sc), "fit_min_source": min(sc.values()), "fit_max_source": max(sc.values()),
                      "classes_in_fit": {a: int(len(set(np.unique(c.labels[a][rows])) - {OTHER}))
                                         for a in ATTRS}})
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            lines.append({**base, "kind": "fs_probe", "fit": name, "cfg": "rp256", "key_seed": ks, "attr": a,
                          "n_fit": int(len(rows)), "n_train": int(len(tr)), "n_test": int(len(te)),
                          "lin": float(probe_linear(t[tr], y[tr], t[te], y[te])["ba"]),
                          "knn": float(probe_knn(t[tr], y[tr], t[te], y[te])["ba"]),
                          "mlp": float(probe_mlp_grouped(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx)["ba"])})
    return lines


def job_inlpbal(enc: str, seed_idx: int) -> list:
    """The INLP block of run_imbalance_hyper.job_imbalance, unchanged, for one split."""
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    dsub = balanced_def(c, dd, seed_idx)
    y = c.labels["src"]
    lines = []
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


_SCREEN: dict = {}


def _screen_pairs(c) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of different fingers above the strict threshold (the screen of run_extra2.dupscreen), cached per process."""
    if "pairs" not in _SCREEN:
        e = load_embeddings(SCREEN_ENC)
        res = dup_screen(l2n(e - e.mean(0)), c.ids, c.labels["src"], fmr=SCREEN_FMR)
        _SCREEN["pairs"] = (res["pi"], res["pj"])
        _SCREEN["thr"] = res["thr"]
    return _SCREEN["pairs"]


def job_dupsens(enc: str, seed_idx: int) -> list:
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = _base(enc, seed_idx, sp, x)
    pi, pj = _screen_pairs(c)
    in_atk, in_tgt = np.zeros(len(c.ids), bool), np.zeros(len(c.ids), bool)
    in_atk[atk], in_tgt[tg] = True, True
    cross = (in_atk[pi] & in_tgt[pj]) | (in_tgt[pi] & in_atk[pj])
    a_side = np.where(in_atk[pi[cross]], pi[cross], pj[cross])
    t_side = np.where(in_tgt[pi[cross]], pi[cross], pj[cross])
    drop_t, drop_a = np.unique(t_side), np.unique(a_side)
    variants = {"none": (atk, tg),
                "excl_tgt": (atk, np.setdiff1d(tg, drop_t)),
                "excl_both": (np.setdiff1d(atk, drop_a), np.setdiff1d(tg, drop_t))}
    src = c.labels["src"]
    lines = [{**base, "kind": "ds_split", "screen_encoder": SCREEN_ENC, "fmr": SCREEN_FMR, "thr": _SCREEN["thr"],
              "n_pairs": int(len(pi)), "n_cross_atk_tgt": int(cross.sum()),
              "n_tgt_dropped": int(len(drop_t)), "n_atk_dropped": int(len(drop_a)),
              "tgt_dropped_by_source": class_counts(src[drop_t]) if len(drop_t) else {},
              "atk_dropped_by_source": class_counts(src[drop_a]) if len(drop_a) else {}}]
    for cfg in ("raw", "rp256"):
        t, ks = _templates(cfg, x, c, dd, seed_idx, p0)
        for vname, (atk_v, tg_v) in variants.items():
            for a in ATTRS:
                y = c.labels[a]
                tr, te = in_scope(atk_v, y), in_scope(tg_v, y)
                lb = probe_linear(t[tr], y[tr], t[te], y[te], return_pred=True)
                kp = probe_knn(t[tr], y[tr], t[te], y[te], return_pred=True)
                rec = {**base, "kind": "ds_probe", "variant": vname, "cfg": cfg, "key_seed": ks, "attr": a,
                       "n_train": int(len(tr)), "n_test": int(len(te)), "lin": float(lb["ba"]), "knn": float(kp["ba"])}
                if a == "src":
                    rec["rec_lin"] = per_class_recall(y[te], lb["pred"])
                    rec["rec_knn"] = per_class_recall(y[te], kp["pred"])
                lines.append(rec)
    return lines


JOBS = {"fitsize": job_fitsize, "inlpbal": job_inlpbal, "dupsens": job_dupsens}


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
    ap.add_argument("--splits", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=25)
    args = ap.parse_args()
    jobs = [(e, int(s)) for e in args.encoders.split(",") for s in args.splits.split(",")]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = {pool.submit(run_job, args.what, e, s, args.out): (e, s) for e, s in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {args.what} {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
