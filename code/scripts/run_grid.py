"""Main grid: attribute leakage and biometric utility for every encoder x split x transform x erasure state.

One job = (encoder, split seed). Within a job every configuration uses one fresh key per (split, configuration),
shared by the unerased and the erased pipeline so that their difference is paired. Writes JSON lines of aggregate
metrics only.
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

from attrleak.core import (ATTRS, CONFIGS, OTHER, Leace, cluster_attack, haar_columns, l2n, load_corpus,
                           load_embeddings, make_templates, onehot, probe_knn, probe_linear, probe_mlp,
                           quality_regression, split_groups, utility)

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"


def attack_all(t, c, sp, attrs, seed, mlp=True):
    rows = []
    atk, tgt = sp["atk"], sp["tgt"]
    for a in attrs:
        y = c.labels[a]
        tr = atk[y[atk] != OTHER]
        te = tgt[y[tgt] != OTHER]
        r = {"attr": a, "n_train": int(len(tr)), "n_test": int(len(te)),
             "k_test": int(len(np.unique(y[te]))), "k_train": int(len(np.unique(y[tr])))}
        r.update({f"lin_{k}": v for k, v in probe_linear(t[tr], y[tr], t[te], y[te]).items()})
        if mlp:
            r.update({f"mlp_{k}": v for k, v in probe_mlp(t[tr], y[tr], t[te], y[te], seed).items()})
        r.update({f"knn_{k}": v for k, v in probe_knn(t[tr], y[tr], t[te], y[te]).items()})
        r.update({f"clu_{k}": v for k, v in cluster_attack(t[te], y[te], seed).items()})
        if a == "qual":
            r.update(quality_regression(t[tr], c.nfiq2[tr], t[te], c.nfiq2[te]))
        rows.append(r)
    return rows


def run_job(enc: str, seed_idx: int, era: str, configs: tuple, out: str, single_attr: bool, key_disp: int) -> str:
    """One job = (encoder, split, erasure state); the 'none' job also runs single-attribute LEACE and key dispersion."""
    t0 = time.time()
    path = Path(out) / f"grid_{enc}_s{seed_idx}_{era}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx} {era}: exists, skipped"
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = load_embeddings(enc)
    split_seed = 1000 + seed_idx
    sp = split_groups(c, split_seed)
    d = e.shape[1]
    mu = e[sp["def"]].mean(0)
    x = l2n(e - mu)
    p0 = 384 if enc.startswith("deepprint") else 512
    base = {"enc": enc, "seed": seed_idx, "split_seed": split_seed, "dim": d,
            "n_def": int(len(sp["def"])), "n_atk": int(len(sp["atk"])), "n_tgt": int(len(sp["tgt"])),
            "data_source": "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"}
    lines = []
    dd, tg = sp["def"], sp["tgt"]
    # Joint LEACE over the four attribute variables (each with an OTHER class outside its scope).
    z = np.hstack([onehot(c.labels[a])[0] for a in ATTRS])
    denom = np.mean(np.sum((x[tg] - x[dd].mean(0)) ** 2, 1))
    if era == "none":
        xe = x
    elif era == "leace":
        lj = Leace().fit(x[dd], z[dd])
        xe = lj.transform(x)
        zc = z[dd] - z[dd].mean(0)
        xc = xe[dd] - xe[dd].mean(0)
        xc0 = x[dd] - x[dd].mean(0)
        lines.append({**base, "kind": "leace_fit", "rank": int(lj.rank),
                      "cov_before": float(np.abs(xc0.T @ zc / len(dd)).max()),
                      "cov_after": float(np.abs(xc.T @ zc / len(dd)).max()),
                      "rel_edit_tgt": float(np.mean(np.sum((xe[tg] - x[tg]) ** 2, 1)) / denom)})
    elif era == "leace_db":
        # Operator-side variant: fitted on the enrolled database (DEF and the enrolled TGT fingers, whose acquisition
        # metadata the operator records at enrolment); the attacker's labelled set (ATK) stays outside.
        db = np.concatenate([dd, tg])
        ldb = Leace().fit(x[db], z[db])
        xe = ldb.transform(x)
        xct = xe[tg] - xe[tg].mean(0)
        zt = z[tg] - z[tg].mean(0)
        lines.append({**base, "kind": "leace_db_fit", "rank": int(ldb.rank),
                      "cov_after_tgt": float(np.abs(xct.T @ zt / len(tg)).max()),
                      "rel_edit_tgt": float(np.mean(np.sum((xe[tg] - x[tg]) ** 2, 1)) / denom)})
    else:
        raise ValueError(era)

    for cfg in configs:
        key_seed = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)
        t, binary = make_templates(cfg, xe, xe[dd], c.ids[dd], key_seed, p0)
        for r in attack_all(t, c, sp, ATTRS, seed_idx):
            lines.append({**base, "kind": "attack", "erasure": era, "cfg": cfg, "key_seed": key_seed, **r})
        u = utility(t[tg], c.ids[tg], binary)
        lines.append({**base, "kind": "utility", "erasure": era, "cfg": cfg, "key_seed": key_seed, **u})

    if era == "none" and single_attr:
        for a in ATTRS:
            za = onehot(c.labels[a])[0]
            xs = Leace().fit(x[dd], za[dd]).transform(x)
            for r in attack_all(xs, c, sp, ATTRS, seed_idx):
                lines.append({**base, "kind": "attack", "erasure": f"leace_{a}", "cfg": "raw", **r})
            u = utility(xs[tg], c.ids[tg], False)
            lines.append({**base, "kind": "utility", "erasure": f"leace_{a}", "cfg": "raw", **u})

    for kidx in range(key_disp if era == "none" else 0):  # key dispersion: two keyed configurations
        for cfg in ("rp256", "bh512"):
            ks = 9_000_000 + 1000 * seed_idx + 10 * kidx + CONFIGS.index(cfg)
            t, binary = make_templates(cfg, x, x[dd], c.ids[dd], ks, p0)
            for r in attack_all(t, c, sp, ("src", "dev"), seed_idx, mlp=False):
                lines.append({**base, "kind": "keydisp", "erasure": "none", "cfg": cfg, "key_seed": ks, **r})

    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx} {era}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default="vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--workers", type=int, default=25)
    ap.add_argument("--no-single", action="store_true")
    ap.add_argument("--key-disp", type=int, default=5)
    args = ap.parse_args()
    encs = args.encoders.split(",")
    configs = tuple(args.configs.split(","))
    jobs = [(e, s, era) for s in range(args.seeds) for e in encs for era in ("none", "leace", "leace_db")]
    si, sn = (int(v) for v in args.shard.split('/'))
    jobs = jobs[si::sn]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = {pool.submit(run_job, e, s, era, configs, args.out, not args.no_single,
                            args.key_disp if s == 0 else 0): (e, s, era) for e, s, era in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
