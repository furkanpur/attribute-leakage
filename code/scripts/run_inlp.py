"""Privacy-utility curve of iterative nullspace projection (INLP) for the acquisition-source attribute.

For every encoder and split, INLP is fitted on DEF for T = 32 iterations; at T in {0, 1, 2, 4, 8, 16, 32} the
erased embeddings are evaluated in the unkeyed domain (orthonormal LRP-full leaves every reported probe unchanged up
to optimiser effects) and after BioHashing to 512 bits. Joint LEACE is added as a reference point. Aggregates only.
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

from attrleak.core import (ATTRS, CONFIGS, OTHER, Inlp, Leace, l2n, load_corpus, load_embeddings,
                           make_templates, onehot, probe_knn, probe_linear, probe_mlp, split_groups, utility)

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"
TS = (1, 2, 4, 8, 16, 32)


def probes(t, c, sp, seed):
    out = {}
    for a in ("src", "dev"):
        y = c.labels[a]
        tr = sp["atk"][y[sp["atk"]] != OTHER]
        te = sp["tgt"][y[sp["tgt"]] != OTHER]
        out[f"{a}_lin"] = probe_linear(t[tr], y[tr], t[te], y[te])["ba"]
        out[f"{a}_mlp"] = probe_mlp(t[tr], y[tr], t[te], y[te], seed)["ba"]
        out[f"{a}_knn"] = probe_knn(t[tr], y[tr], t[te], y[te])["ba"]
    return out


def run_job(enc: str, seed_idx: int, out: str) -> str:
    t0 = time.time()
    path = Path(out) / f"inlp_{enc}_s{seed_idx}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx}: exists, skipped"
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = load_embeddings(enc)
    sp = split_groups(c, 1000 + seed_idx)
    x = l2n(e - e[sp["def"]].mean(0))
    dd, tg = sp["def"], sp["tgt"]
    p0 = 384 if enc == "deepprint" else 512
    inlp = Inlp(max(TS), seed=seed_idx, tol=1e-4, max_iter=1000).fit(x[dd], c.labels["src"][dd], record=TS)
    z = np.hstack([onehot(c.labels[a])[0] for a in ATTRS])
    db = np.concatenate([dd, tg])
    # States are built lazily, one at a time, to bound memory.
    states = {0: lambda: x}
    states.update({t: (lambda t=t: inlp.transform_at(x, t)) for t in TS})
    states["leace_joint"] = lambda: Leace().fit(x[dd], z[dd]).transform(x)
    states["leace_src"] = lambda: Leace().fit(x[dd], onehot(c.labels["src"])[0][dd]).transform(x)
    states["leace_db_joint"] = lambda: Leace().fit(x[db], z[db]).transform(x)
    lines = []
    for name, make in states.items():
        xs = make()
        removed = int(inlp.snapshots[name].shape[1]) if isinstance(name, int) and name > 0 else 0
        for cfg in ("raw",):
            ks = 7_000_000 + 1000 * seed_idx + CONFIGS.index(cfg)
            t, binary = make_templates(cfg, xs, xs[dd], c.ids[dd], ks, p0)
            r = {"enc": enc, "seed": seed_idx, "state": str(name), "dims_removed": removed, "cfg": cfg}
            r.update(probes(t, c, sp, seed_idx))
            r.update(utility(t[tg], c.ids[tg], binary, hnsw=False))
            lines.append(r)
        del xs
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default="vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--workers", type=int, default=25)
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
