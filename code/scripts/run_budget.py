"""Attacker label budget: probe accuracy when A1 holds only a fraction of the ATK partition units.

Raw templates (equivalent to RP-full for the linear and k-NN probes by Proposition 1) and RP-256, unerased.
Within each source a fraction of the ATK units is kept (at least one unit per source). Aggregates only.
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

from attrleak.core import (ATTRS, CONFIGS, OTHER, l2n, load_corpus, load_embeddings, make_templates, probe_knn,
                           probe_linear, split_groups)

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"
FRACS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)


def run_job(enc: str, seed_idx: int, out: str) -> str:
    t0 = time.time()
    path = Path(out) / f"budget_{enc}_s{seed_idx}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx}: exists, skipped"
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = load_embeddings(enc)
    sp = split_groups(c, 1000 + seed_idx)
    x = l2n(e - e[sp["def"]].mean(0))
    dd = sp["def"]
    p0 = 384 if enc == "deepprint" else 512
    rng = np.random.default_rng(50_000 + seed_idx)
    atk = sp["atk"]
    src = c.labels["src"]
    units = {s: np.unique(c.groups[atk][src[atk] == s]) for s in np.unique(src[atk])}
    perm = {s: rng.permutation(u) for s, u in units.items()}
    lines = []
    for cfg in ("raw", "rp256"):
        ks = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)
        t, _ = make_templates(cfg, x, x[dd], c.ids[dd], ks, p0)
        for frac in FRACS:
            keep = np.concatenate([perm[s][:max(1, int(round(frac * len(perm[s]))))] for s in perm])
            rows_atk = atk[np.isin(c.groups[atk], keep)]
            for a in ATTRS:
                y = c.labels[a]
                tr = rows_atk[y[rows_atk] != OTHER]
                te = sp["tgt"][y[sp["tgt"]] != OTHER]
                r = {"enc": enc, "seed": seed_idx, "cfg": cfg, "frac": frac, "attr": a, "n_train": int(len(tr)),
                     "n_train_fingers": int(len(np.unique(c.ids[tr]))), "k_train": int(len(np.unique(y[tr])))}
                if len(np.unique(y[tr])) < 2:
                    r.update({"lin_ba": np.nan, "knn_ba": np.nan})
                else:
                    r["lin_ba"] = probe_linear(t[tr], y[tr], t[te], y[te])["ba"]
                    r["knn_ba"] = probe_knn(t[tr], y[tr], t[te], y[te], k=min(15, len(tr) - 1))["ba"]
                lines.append(r)
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default="vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = [(e, s) for s in range(args.seeds) for e in args.encoders.split(",")]
    si, sn = (int(v) for v in args.shard.split('/'))
    jobs = jobs[si::sn]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = {pool.submit(run_job, e, s, args.out): (e, s) for e, s in jobs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAILED {futs[f]}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
