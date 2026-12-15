"""DeepPrint (flx TexMinu, released weights) re-extraction with flx's preprocessing for real images (R1-1).

Runs inside the GPU extraction container with no network; images, the D2 manifest, the stored DeepPrint embeddings,
the flx checkout (commit 7accfca, mounted at /flx and on PYTHONPATH) and the weights are mounted read-only.

orig     the chain of the first extraction (flx's SFinGe chain: binarise the full image with ridge width 5.0, pad
         with black to a square, resize to 299 x 299) on every ninth image, compared with the stored embeddings;
<g>_w<r> flx's chain for real images (flx/data/image_loader.py and flx/setup/datasets.py): pad with white to a
         square (fill=1.0), resize to 299 x 299 (antialiased), then binarise with ridge width r; g is 'whole' (the
         full image) or 'crop' (the fingerprint foreground box of attrleak.geometry, one block of margin).
Ridge widths 3.0, 3.8 and 4.8 bracket flx's values for real sensors (3.8 MCYT optical, 4.8 MCYT capacitive).
flx's pad asserts a square after symmetric padding, so one column or row of the fill value is appended when the
height-width difference is odd. Feature = [texture (256) | minutia (256)], L2-normalised. Row i of each output
belongs to row i of the D2 manifest. Only arrays and an aggregate summary are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as VTF

from attrleak.geometry import foreground_box

WIDTHS = (3.0, 3.8, 4.8)
GEOMS = ("whole", "crop")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def even_square_pad(t: torch.Tensor, fill: float) -> torch.Tensor:
    """Append one column (taller image) or row (wider image) of `fill` when |h - w| is odd (flx asserts a square)."""
    h, w = t.shape[-2], t.shape[-1]
    if (h - w) % 2:
        if h > w:
            t = torch.cat([t, torch.full((t.shape[0], h, 1), fill, dtype=t.dtype)], dim=2)
        else:
            t = torch.cat([t, torch.full((t.shape[0], 1, w), fill, dtype=t.dtype)], dim=1)
    return t


class Prep:
    """Per-image preprocessing; binarisers are created lazily per thread (flx's binariser is not shared state-free)."""

    def __init__(self):
        import threading
        self.local = threading.local()

    def binarizer(self, width: float):
        from flx.image_processing.binarization import LazilyAllocatedBinarizer
        cache = getattr(self.local, "bins", None)
        if cache is None:
            cache = self.local.bins = {}
        if width not in cache:
            cache[width] = LazilyAllocatedBinarizer(width)
        return cache[width]

    def __call__(self, path: str, variant: str):
        from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        info = {"h": int(g.shape[0]), "w": int(g.shape[1])}
        if variant == "orig":
            t = self.binarizer(5.0)(VTF.to_tensor(g))
            t = pad_and_resize_to_deepprint_input_size(even_square_pad(t, 0.0), fill=0.0)
            return t, info
        geom, w = variant.split("_w")
        if geom == "crop":
            (x0, y0, x1, y1), ok = foreground_box(g)
            info.update({"found": bool(ok), "kept": (x1 - x0) * (y1 - y0) / float(g.shape[0] * g.shape[1])})
            g = g[y0:y1, x0:x1]
        t = pad_and_resize_to_deepprint_input_size(even_square_pad(VTF.to_tensor(g), 1.0), fill=1.0)
        return self.binarizer(float(w))(t), info


@torch.inference_mode()
def embed(model, prep: Prep, paths: list[str], variant: str, batch: int, workers: int):
    feats, infos = [], []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(paths), batch):
            res = list(pool.map(lambda p: prep(p, variant), paths[i:i + batch]))
            x = torch.stack([r[0] for r in res]).cuda()
            infos += [r[1] for r in res]
            out = model(x)
            feats.append(torch.cat([out.texture_embeddings, out.minutia_embeddings], dim=1).float().cpu().numpy())
            if (i // batch) % 20 == 0:
                print(f"[deepprint/{variant}] {i + len(res)}/{len(paths)}", flush=True)
    e = np.concatenate(feats)
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32), infos


def main() -> None:
    from flx.models.deep_print_arch import DeepPrint_TexMinu

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/grip/manifest.parquet")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--stored", default="/data/grip/emb_deepprint.npy")
    ap.add_argument("--weights", default="/models/deepprint/best_model.pyt")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--variants", default=",".join(f"{g}_w{w}" for g in GEOMS for w in WIDTHS))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    man = pd.read_parquet(args.manifest)
    paths = [str(Path(args.image_root) / p) for p in man["path"]]
    out = Path(args.out)
    model = DeepPrint_TexMinu(8000, 256, 256)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.eval().cuda()
    prep = Prep()
    summary = {"data_source": "real: D2 manifest (GRIP-1.0 real, development folds 0-4), 18,493 images",
               "rows": int(len(man)), "weights_sha256": sha256(Path(args.weights)), "flx_commit": "7accfca",
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "variants": {}}
    check = np.arange(0, len(paths), 9)
    ref = np.load(args.stored)
    e, _ = embed(model, prep, [paths[i] for i in check], "orig", args.batch, args.workers)
    cos = np.einsum("ij,ij->i", e, ref[check])
    summary["orig_check"] = {"rows": int(len(check)), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}
    print(f"[deepprint] reproduction of the stored embeddings: {summary['orig_check']}", flush=True)
    for variant in [v for v in args.variants.split(",") if v]:
        t0 = time.time()
        e, infos = embed(model, prep, paths, variant, args.batch, args.workers)
        f = out / f"emb_deepprint_{variant}.npy"
        np.save(f, e)
        rec = {"shape": list(e.shape), "seconds": round(time.time() - t0, 1), "sha256": sha256(f),
               "ms_per_image": round(1000 * (time.time() - t0) / len(paths), 2),
               "cosine_to_original_mean": float(np.einsum("ij,ij->i", e, ref).mean())}
        if variant.startswith("crop"):
            d = pd.DataFrame(infos)
            rec["foreground_found"] = float(d["found"].mean())
            rec["kept_area_median"] = float(d["kept"].median())
        summary["variants"][variant] = rec
        print(f"[deepprint/{variant}] done {rec}", flush=True)
        (out / "dp_extract_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "dp_extract_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
