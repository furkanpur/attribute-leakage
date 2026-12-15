"""Embed the D2 images with the two DINOv2-style fingerprint ViT checkpoints (ViT-Base, ViT-Large).

Runs inside the GPU extraction container with the image tree, the checkpoints and the D2 manifest mounted
read-only and no network. The preprocessing is the locked recipe of the conference-paper extraction:
PIL open, convert to RGB, bilinear resize to 224 x 224, scale to [0, 1], normalise with the fingerprint
channel statistics, CLS token of the last hidden state, bf16 autocast on CUDA, L2 normalisation, float32.
Row i of each output belongs to row i of the D2 manifest. Only arrays and an aggregate summary are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

MEAN = np.asarray((0.761, 0.760, 0.760), dtype=np.float32)[:, None, None]
STD = np.asarray((0.287, 0.287, 0.288), dtype=np.float32)[:, None, None]


def preprocess(path: str) -> np.ndarray:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr.transpose(2, 0, 1) - MEAN) / STD


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selftest(emb: np.ndarray, ids: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    by_id: dict[str, list[int]] = {}
    for i, k in enumerate(ids):
        by_id.setdefault(k, []).append(i)
    keys = sorted(by_id)
    same = [float(emb[by_id[k][0]] @ emb[by_id[k][1]]) for k in keys[:1000] if len(by_id[k]) > 1]
    diff = []
    for _ in range(1000):
        a, b = rng.choice(len(keys), 2, replace=False)
        diff.append(float(emb[by_id[keys[a]][0]] @ emb[by_id[keys[b]][0]]))
    res = {"same_mean": float(np.mean(same)), "diff_mean": float(np.mean(diff))}
    res["separated"] = bool(res["same_mean"] > res["diff_mean"])
    return res


@torch.inference_mode()
def embed(model, paths: list[str], batch: int, workers: int) -> np.ndarray:
    feats = []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(paths), batch):
            x = np.stack(list(pool.map(preprocess, paths[i:i + batch])))
            xb = torch.from_numpy(x).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=xb)
            feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())
            if (i // batch) % 10 == 0:
                print(f"[embed] {i + len(x)}/{len(paths)}", flush=True)
    e = np.concatenate(feats)
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    from transformers import AutoModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/d2/manifest.parquet")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--models", default="/models")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(0)
    man = pd.read_parquet(args.manifest)
    paths = [str(Path(args.image_root) / p) for p in man["path"]]
    out = Path(args.out)
    summary = {"data_source": "real: D2 manifest (GRIP-1.0 real, development folds 0-4), 18,493 images",
               "rows": int(len(man)), "recipe": "PIL RGB, bilinear 224x224, /255, mean (0.761,0.760,0.760), "
               "std (0.287,0.287,0.288), CLS, bf16 autocast, L2", "models": {},
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    for name, ckpt in (("vitb", "gazi_base_extended"), ("vitl", "gazi_large_extended")):
        cdir = Path(args.models) / ckpt
        model = AutoModel.from_pretrained(str(cdir)).eval().cuda()
        t0 = time.time()
        emb = embed(model, paths, args.batch, args.workers)
        sec = time.time() - t0
        st = selftest(emb, man["identity"].to_numpy().astype(str))
        np.save(out / f"emb_{name}.npy", emb)
        summary["models"][name] = {"checkpoint": ckpt, "weights_sha256": sha256(cdir / "model.safetensors"),
                                   "shape": list(emb.shape), "seconds": round(sec, 1), "selftest": st}
        print(f"[extract] {name} {emb.shape} {sec:.1f}s {st}", flush=True)
        del model
        torch.cuda.empty_cache()
    (out / "extract_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
