"""Select the DeepPrint preprocessing variant (R1-1). Runs in the network-less CPU container.

Criterion fixed before the runs: the lowest identity EER on the development (DEF) images of split 0,
over all pairs of DEF images. The criterion uses identity labels only, never attribute labels. Split 0's DEF images
serve as attacker or target images in other splits, which the paper states. For the Supplementary Material, every
candidate's EER and exact-search Rank-1 on the DEF and target (TGT) images of all five splits are also recorded.
Writes /out/dp_selection.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from attrleak.core import load_corpus, split_groups, utility

MANIFEST, GRIP_MANIFEST = "/data/grip/manifest.parquet", "/data/gripman/MANIFEST.csv"


def _job(args):
    name, path, seed = args
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    e = np.load(path).astype(np.float64)
    part = split_groups(c, 1000 + seed)
    out = {"variant": name, "seed": seed}
    for k in ("def", "tgt"):
        u = utility(e[part[k]], c.ids[part[k]], binary=False, hnsw=False)
        out[f"{k}_eer"] = 100 * u["eer"]
        out[f"{k}_rank1"] = 100 * u["rank1"]
        out[f"{k}_tar_fmr01"] = 100 * u["tar_fmr01"]
    print(out, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dp-dir", default="/data/dp")
    ap.add_argument("--orig", default="/data/grip/emb_deepprint.npy")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cands = {p.stem.replace("emb_deepprint_", ""): str(p) for p in sorted(Path(args.dp_dir).glob("emb_deepprint_*.npy"))}
    cands["orig"] = args.orig
    jobs = [(n, p, s) for n, p in cands.items() for s in range(5)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_job, jobs))
    sel_pool = {r["variant"]: r["def_eer"] for r in rows if r["seed"] == 0 and r["variant"] != "orig"}
    selected = min(sel_pool, key=sel_pool.get)
    summ = {"criterion": "lowest EER over all pairs of split-0 DEF images (identity labels only)",
            "selected": selected, "split0_def_eer": sel_pool, "rows": rows}
    for n in cands:
        r = [x for x in rows if x["variant"] == n]
        summ.setdefault("means", {})[n] = {k: float(np.mean([x[k] for x in r])) for k in
                                           ("def_eer", "tgt_eer", "tgt_rank1", "tgt_tar_fmr01")}
    Path(args.out, "dp_selection.json").write_text(json.dumps(summ, indent=1))
    print("selected", selected, sel_pool, flush=True)


if __name__ == "__main__":
    main()
