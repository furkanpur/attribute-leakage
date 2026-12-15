"""MLP probe with grouped early stopping for every cell of the main grid and of the image-format control.

The probe is run_revision.probe_mlp_grouped: the network, penalty, optimiser and stopping rule of probe_mlp, but the
early-stopping validation rows are whole partition units of the attacker's set, held out before class-balanced
oversampling, and scored by balanced accuracy. Splits, erasers, keys and seeds are those of run_grid.py, so each
value replaces the grid's MLP value of the same cell (aggregate.py --mlp-grouped). The cells already computed in
run_revision.py (no erasure and DB fit, raw and RP-256) are recomputed and must agree with those records.
Writes JSON lines of aggregate metrics only.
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

from attrleak.core import ATTRS, CONFIGS, Leace, onehot
from scripts.run_revision import _setup, _templates, in_scope, probe_mlp_grouped

MAIN = ("vitb", "vitl", "fingervit", "deepprint", "ctrlvit")
CONTROL = ("ctrlvitpad", "ctrlvitcrop", "vitbpad", "vitbcrop", "vitlpad", "vitlcrop", "fingervitpad", "fingervitcrop",
           "deepprintpad", "deepprintcrop")
IDENTITY = ("dinov2b",)      # identity-training control (scripts/r2_extract_dinov2.py): raw and RP-256 cells only


def cells(enc: str) -> list[tuple[str, str]]:
    if enc in CONTROL or enc in IDENTITY:
        return [(era, cfg) for era in ("none", "leace", "leace_db") for cfg in ("raw", "rp256")]
    return [(era, cfg) for era in ("none", "leace", "leace_db") for cfg in CONFIGS] + \
        [(f"leace_{a}", "raw") for a in ATTRS]


def run_job(enc: str, seed_idx: int, out: str) -> str:
    path = Path(out) / f"mlpg_{enc}_s{seed_idx}.jsonl"
    if path.exists():
        return f"{enc} s{seed_idx}: exists, skipped"
    t0 = time.time()
    c, sp, x, z, p0 = _setup(enc, seed_idx)
    dd, atk, tg = sp["def"], sp["atk"], sp["tgt"]
    base = {"enc": enc, "seed": seed_idx, "split_seed": 1000 + seed_idx,
            "data_source": "real: D2 (GRIP-1.0 real dev folds 0-4, 18,493 images, 3,140 fingers)"}
    erased = {}
    lines = []
    for era, cfg in cells(enc):
        if era not in erased:
            if era == "none":
                erased[era] = x
            elif era == "leace":
                erased[era] = Leace().fit(x[dd], z[dd]).transform(x)
            elif era == "leace_db":
                db = np.concatenate([dd, tg])
                erased[era] = Leace().fit(x[db], z[db]).transform(x)
            else:                                   # single-attribute LEACE fitted on DEF, as in run_grid.py
                za = onehot(c.labels[era[len("leace_"):]])[0]
                erased[era] = Leace().fit(x[dd], za[dd]).transform(x)
        t = _templates(cfg, erased[era], c, dd, seed_idx, p0)
        for a in ATTRS:
            y = c.labels[a]
            tr, te = in_scope(atk, y), in_scope(tg, y)
            lines.append({"kind": "mlp_grouped", **base, "erasure": era, "cfg": cfg, "attr": a,
                          **probe_mlp_grouped(t[tr], y[tr], c.groups[tr], t[te], y[te], seed_idx)})
    for ln in lines:
        ln["job_seconds"] = round(time.time() - t0, 1)
    path.write_text("".join(json.dumps(ln, default=float) + "\n" for ln in lines))
    return f"{enc} s{seed_idx}: {len(lines)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--encoders", default=",".join(MAIN + CONTROL))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=25)
    args = ap.parse_args()
    encs = args.encoders.split(",")
    jobs = [(e, s) for e in encs for s in range(args.seeds)]          # main encoders first (longest jobs)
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
