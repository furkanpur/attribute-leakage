"""Identity-training control: embed the D2 images with ctrl-vit's backbone before fine-tuning (facebook/dinov2-base).

ctrl-vit is facebook/dinov2-base (revision f9e44c814b77203eaa57a6bdbbd535f21ede1415, model.safetensors SHA-256
d73036b5...) fine-tuned with an ArcFace head (Supplementary Section S2). Embedding the corpus with the same weights
before fine-tuning, through exactly ctrl-vit's extraction recipe (scripts/extract_geo.py: torchvision resize to
224 x 224, ImageNet channel statistics, fp32 with TF32 off, classification token of the last layer, L2-normalised),
isolates the effect of identity training: same architecture, same input, same pooling.

Runs in the GPU extraction container with no network; images, manifest, stored ctrl-vit embeddings and both weight
directories are mounted read-only. Check first: ctrl-vit's recipe on every ninth image reproduces the stored ctrl-vit
matrix. Writes the embedding matrix (row i = row i of the D2 manifest) and an aggregate summary only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.extract_geo import embed, selftest, sha256

DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"


def main() -> None:
    from transformers import Dinov2Model

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/grip/manifest.parquet")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--dino", default=f"/models/dinov2base/snapshots/{DINO_REVISION}")
    ap.add_argument("--ctrl", default="/models/ctrlvit")
    ap.add_argument("--ctrl-emb", default="/data/ctrl/emb_ctrlvit.npy")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    man = pd.read_parquet(args.manifest)
    paths = [str(Path(args.image_root) / p) for p in man["path"]]
    ids = man["identity"].to_numpy().astype(str)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"data_source": "real: D2 manifest (GRIP-1.0 real, development folds 0-4), 18,493 images",
               "rows": int(len(man)), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
               "recipe": "ctrl-vit's: torchvision Resize((224,224)), ImageNet mean/std, fp32, TF32 off, CLS, L2"}

    # 1. the recipe reproduces the stored ctrl-vit embeddings
    check = np.arange(0, len(paths), 9)
    ctrl = Dinov2Model.from_pretrained(args.ctrl).eval().cuda()
    e, _ = embed(ctrl, "ctrlvit", [paths[i] for i in check], "orig", args.batch, args.workers)
    cos = np.einsum("ij,ij->i", e, np.load(args.ctrl_emb)[check])
    summary["ctrl_recipe_check"] = {"rows": int(len(check)), "min_cosine": float(cos.min()),
                                    "mean_cosine": float(cos.mean())}
    del ctrl
    torch.cuda.empty_cache()
    if cos.min() < 0.999:
        raise SystemExit(f"ctrl-vit recipe does not reproduce the stored embeddings: min cosine {cos.min():.6f}")

    # 2. the backbone before fine-tuning, same recipe
    wsha = sha256(Path(args.dino) / "model.safetensors")
    if wsha != DINO_SHA256:
        raise SystemExit(f"unexpected dinov2-base weights: {wsha}")
    dino = Dinov2Model.from_pretrained(args.dino).eval().cuda()
    e, _ = embed(dino, "ctrlvit", paths, "orig", args.batch, args.workers)
    np.save(out / "emb_dinov2b.npy", e)
    summary["dinov2b"] = {"repo": "facebook/dinov2-base", "revision": DINO_REVISION, "weights_sha256": wsha,
                          "dim": int(e.shape[1]), "selftest": selftest(e, ids),
                          "embedding_sha256": hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest(),
                          "file_sha256": sha256(out / "emb_dinov2b.npy")}
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "dinov2b_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
