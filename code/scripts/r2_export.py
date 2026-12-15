"""Release lists (no image data): the split manifests of the article and ctrl-vit's training list.

--what splits     for each split s in 0-4, <out>/split_<s>.csv with one row per corpus image: relative path in the
                  GRIP-1.0 compilation, finger label, source, partition unit and partition (def / atk / tgt), in the
                  order of the D2 manifest. split_groups(corpus, 1000 + s) of attrleak.core regenerates the same lists.
--what trainlist  <out>/train_list.csv from ctrl-vit's training manifest (SHA-256 checked against the run record):
                  relative path, finger label, source and role (train / val) only.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from attrleak.core import load_corpus, split_groups
from scripts.run_imbalance_hyper import GRIP_MANIFEST, MANIFEST

TRAIN_MANIFEST_SHA256 = "6931d2ba692c23d7509cd649c190b25304742cb461da510d88b304907a743e86"
KEEP = ("path", "identity", "source", "role", "split", "partition")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_splits(out: Path, n: int = 5) -> None:
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    for s in range(n):
        sp = split_groups(c, 1000 + s)
        part = np.full(len(c.ids), "", dtype=object)
        for k, rows in sp.items():
            part[rows] = k
        if (part == "").any():
            raise SystemExit(f"split {s}: {int((part == '').sum())} images without a partition")
        df = pd.DataFrame({"path": c.man["path"].astype(str).to_numpy(), "finger": c.ids,
                           "source": c.labels["src"], "unit": c.groups, "partition": part})
        df.to_csv(out / f"split_{s}.csv", index=False)
        print(s, df["partition"].value_counts().to_dict(), flush=True)


def export_trainlist(manifest: Path, out: Path) -> None:
    sha = _sha(manifest)
    if sha != TRAIN_MANIFEST_SHA256:
        raise SystemExit(f"training manifest SHA-256 {sha} differs from the run record")
    m = pd.read_parquet(manifest)
    if "val" in m.columns and "role" not in m.columns:     # the training script's train / validation flag
        m["role"] = np.where(m["val"].astype(bool), "val", "train")
    cols = [k for k in KEEP if k in m.columns]
    print("columns in manifest:", list(m.columns), "kept:", cols, flush=True)
    m[cols].to_csv(out / "train_list.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=("splits", "trainlist"))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--train-manifest", default="/data/ctrltrain/manifest.parquet")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.what == "splits":
        export_splits(out)
    else:
        export_trainlist(Path(args.train_manifest), out)


if __name__ == "__main__":
    main()
