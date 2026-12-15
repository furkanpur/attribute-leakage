"""Image-format control: re-embed the D2 images with geometry-standardised inputs (ctrl-vit and ViT-Base).

Runs inside the GPU extraction container with no network; the image tree, the D2 manifest, the stored embeddings and
the two checkpoints are mounted read-only. For each encoder:
  orig  the encoder's original recipe on every ninth image, compared with the stored embedding matrix (a check that
        this script reproduces the original extraction);
  pad   attrleak.geometry 'pad' input (8-bit grey, padded to a square with its own background level);
  crop  attrleak.geometry 'crop' input (8-bit grey, cropped to the fingerprint foreground, padded to a square).
The rest of each recipe is unchanged: ctrl-vit resizes with torchvision to 224 x 224, uses ImageNet channel
statistics and fp32 with TF32 off; ViT-Base resizes bilinearly with PIL to 224 x 224, uses the fingerprint channel
statistics and bf16 autocast; both take the classification token of the last layer and L2-normalise it.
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

from attrleak.geometry import BLOCK, MIN_FG, REL, standardise

IMNET = (np.asarray((0.485, 0.456, 0.406), np.float32)[:, None, None],
         np.asarray((0.229, 0.224, 0.225), np.float32)[:, None, None])
FPRINT = (np.asarray((0.761, 0.760, 0.760), np.float32)[:, None, None],
          np.asarray((0.287, 0.287, 0.288), np.float32)[:, None, None])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_ctrl(img: Image.Image) -> np.ndarray:
    from torchvision import transforms as T
    t = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMNET[0].ravel(), IMNET[1].ravel())])
    return t(img).numpy()


def tensor_vitb(img: Image.Image) -> np.ndarray:
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr.transpose(2, 0, 1) - FPRINT[0]) / FPRINT[1]


def load(path: str, enc: str, variant: str):
    with Image.open(path) as im:
        if variant == "orig":
            img, info = im.convert("RGB"), {}
        else:
            img, info = standardise(im, variant)
    return (tensor_ctrl if enc == "ctrlvit" else tensor_vitb)(img), info


@torch.inference_mode()
def embed(model, enc: str, paths: list[str], variant: str, batch: int, workers: int):
    feats, infos = [], []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(paths), batch):
            res = list(pool.map(lambda p: load(p, enc, variant), paths[i:i + batch]))
            x = torch.from_numpy(np.stack([r[0] for r in res])).cuda()
            infos += [r[1] for r in res]
            if enc == "ctrlvit":
                out = model(pixel_values=x).last_hidden_state[:, 0]
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(pixel_values=x).last_hidden_state[:, 0]
            feats.append(out.float().cpu().numpy())
            if (i // batch) % 20 == 0:
                print(f"[{enc}/{variant}] {i + len(res)}/{len(paths)}", flush=True)
    e = np.concatenate(feats)
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32), infos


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
    return {"same_mean": float(np.mean(same)), "diff_mean": float(np.mean(diff))}


def crop_stats(man: pd.DataFrame, infos: list[dict]) -> dict:
    d = pd.DataFrame(infos)
    d["source"] = man["source"].to_numpy()
    out = {}
    for s, g in d.groupby("source"):
        out[s] = {"images": int(len(g)), "foreground_found": float(g["found"].mean()),
                  "kept_area_p10": float(g["kept"].quantile(0.1)), "kept_area_median": float(g["kept"].median()),
                  "kept_area_p90": float(g["kept"].quantile(0.9))}
    return out


def main() -> None:
    from transformers import AutoModel, Dinov2Model

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/grip/manifest.parquet")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    man = pd.read_parquet(args.manifest)
    paths = [str(Path(args.image_root) / p) for p in man["path"]]
    ids = man["identity"].to_numpy().astype(str)
    out = Path(args.out)
    check = np.arange(0, len(paths), 9)
    spec = {"ctrlvit": (Dinov2Model, "/models/ctrlvit", "/data/ctrl/emb_ctrlvit.npy"),
            "vitb": (AutoModel, "/models/vitb", "/data/vit/emb_vitb.npy")}
    summary = {"data_source": "real: D2 manifest (GRIP-1.0 real, development folds 0-4), 18,493 images",
               "rows": int(len(man)), "geometry": {"block": BLOCK, "rel": REL, "min_fg": MIN_FG},
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "encoders": {}}
    for enc, (cls, wdir, stored) in spec.items():
        model = cls.from_pretrained(wdir).eval().cuda()
        rec = {"weights_sha256": sha256(Path(wdir) / "model.safetensors")}
        ref = np.load(stored)
        e, _ = embed(model, enc, [paths[i] for i in check], "orig", args.batch, args.workers)
        cos = np.einsum("ij,ij->i", e, ref[check])
        rec["orig_check"] = {"rows": int(len(check)), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}
        print(f"[{enc}] reproduction of the stored embeddings: {rec['orig_check']}", flush=True)
        for variant in ("pad", "crop"):
            t0 = time.time()
            e, infos = embed(model, enc, paths, variant, args.batch, args.workers)
            np.save(out / f"emb_{enc}_{variant}.npy", e)
            rec[variant] = {"shape": list(e.shape), "seconds": round(time.time() - t0, 1),
                            "sha256": sha256(out / f"emb_{enc}_{variant}.npy"), "selftest": selftest(e, ids),
                            "cosine_to_original_mean": float(np.einsum("ij,ij->i", e, ref).mean())}
            if variant == "crop" and "crop_by_source" not in summary:
                summary["crop_by_source"] = crop_stats(man, infos)
            print(f"[{enc}/{variant}] done {rec[variant]}", flush=True)
        summary["encoders"][enc] = rec
        del model
        torch.cuda.empty_cache()
    (out / "geo_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
