"""Image-geometry control for the remaining encoders (R3-14), GPU timing (R3-19) and model sizes (R3-12).

Runs inside the GPU extraction container with no network; images, manifest, stored embeddings, checkpoints and the
flx checkout are mounted read-only. Extends scripts/extract_geo.py (ctrl-vit, ViT-Base) to ViT-Large, finger-vit
and DeepPrint with the same two standardised inputs of attrleak.geometry:
  pad   8-bit grey, padded to a square with its own background level;
  crop  8-bit grey, cropped to the fingerprint foreground, then padded the same way.
The rest of each recipe is unchanged: ViT-Large as ViT-Base (PIL bilinear 224 x 224, fingerprint channel statistics,
bf16 autocast); finger-vit torchvision Resize((224, 224)), the same statistics, fp32; DeepPrint the selected real-data
variant (resize the square to 299 x 299, then binarise with the selected ridge width). Every ninth image is first
re-embedded with each encoder's original recipe and compared with the stored embeddings.
Timing: for all five encoders, milliseconds per image of the original recipe on the every-ninth subset (decoding
and preprocessing included, batch 64) and of the network alone on a fixed batch. Sizes: parameter count and number
of layers (transformer blocks for the ViTs; convolution and linear layers for DeepPrint).
Row i of each output belongs to row i of the D2 manifest. Only arrays and an aggregate summary are written.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from attrleak.geometry import standardise
from scripts.extract_geo import FPRINT, IMNET, crop_stats, selftest, sha256, tensor_ctrl, tensor_vitb


def tensor_fingervit(img: Image.Image) -> np.ndarray:
    from torchvision import transforms as T
    t = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(FPRINT[0].ravel(), FPRINT[1].ravel())])
    return t(img).numpy()


TENSOR = {"vitb": tensor_vitb, "vitl": tensor_vitb, "fingervit": tensor_fingervit, "ctrlvit": tensor_ctrl}
BF16 = {"vitb", "vitl"}


class DPPrep:
    def __init__(self, width: float):
        from scripts.extract_deepprint import Prep
        self.prep, self.width = Prep(), width

    def __call__(self, path: str, variant: str, sel: str):
        if variant == "orig":
            return self.prep(path, sel)
        import torchvision.transforms.functional as VTF
        from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size
        with Image.open(path) as im:
            img, info = standardise(im, variant)
        t = pad_and_resize_to_deepprint_input_size(VTF.to_tensor(img.convert("L")), fill=1.0)
        return self.prep.binarizer(self.width)(t), info


def load_vit(path: str, enc: str, variant: str):
    with Image.open(path) as im:
        img, info = (im.convert("RGB"), {}) if variant == "orig" else standardise(im, variant)
    return TENSOR[enc](img), info


@torch.inference_mode()
def embed(model, enc, paths, variant, batch, workers, dp=None, sel=None):
    feats, infos = [], []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(paths), batch):
            if enc == "deepprint":
                res = list(pool.map(lambda p: dp(p, variant, sel), paths[i:i + batch]))
                x = torch.stack([r[0] for r in res]).cuda()
                o = model(x)
                out = torch.cat([o.texture_embeddings, o.minutia_embeddings], dim=1)
            else:
                res = list(pool.map(lambda p: load_vit(p, enc, variant), paths[i:i + batch]))
                x = torch.from_numpy(np.stack([r[0] for r in res])).cuda()
                if enc in BF16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(pixel_values=x).last_hidden_state[:, 0]
                else:
                    out = model(pixel_values=x).last_hidden_state[:, 0]
            infos += [r[1] for r in res]
            feats.append(out.float().cpu().numpy())
            if (i // batch) % 40 == 0:
                print(f"[{enc}/{variant}] {i + len(res)}/{len(paths)}", flush=True)
    e = np.concatenate(feats)
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32), infos


@torch.inference_mode()
def net_ms(model, enc, batch=64, reps=10) -> float:
    shape = (batch, 1, 299, 299) if enc == "deepprint" else (batch, 3, 224, 224)
    x = torch.randn(shape, device="cuda")
    def run():
        if enc == "deepprint":
            return model(x)
        if enc in BF16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(pixel_values=x)
        return model(pixel_values=x)
    for _ in range(3):
        run()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(reps):
        run()
    torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / (reps * batch)


def size(model, enc) -> dict:
    n = int(sum(p.numel() for p in model.parameters()))
    if enc == "deepprint":
        # the embedding path only: the training heads (texture/minutia logits, minutia map) do not enter the feature
        path = [getattr(model, k) for k in ("stem", "texture_branch", "minutia_stem", "minutia_embedding")]
        n_emb = int(sum(p.numel() for m in path for p in m.parameters()))
        layers = int(sum(isinstance(x, (torch.nn.Conv2d, torch.nn.Linear)) for m in path for x in m.modules()))
        return {"parameters": n_emb, "parameters_checkpoint": n, "layers": layers,
                "layer_kind": "convolution and linear layers of the embedding path"}
    return {"parameters": n, "layers": int(model.config.num_hidden_layers), "layer_kind": "transformer blocks",
            "hidden_size": int(model.config.hidden_size), "registers": int(getattr(model.config, "num_register_tokens", 0) or 0)}


def load_model(enc: str, weights: dict):
    from transformers import AutoModel
    if enc == "deepprint":
        from flx.models.deep_print_arch import DeepPrint_TexMinu
        model = DeepPrint_TexMinu(8000, 256, 256)
        model.load_state_dict(torch.load(weights[enc], map_location="cpu", weights_only=True)["model_state_dict"])
        return model.eval().cuda(), sha256(Path(weights[enc]))
    return AutoModel.from_pretrained(weights[enc]).eval().cuda(), sha256(Path(weights[enc]) / "model.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("geo", "timing"), required=True,
                    help="geo: pad/crop embeddings of --encoders; timing: original recipe, ms per image and sizes")
    ap.add_argument("--manifest", default="/data/grip/manifest.parquet")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--dp-variant", default=None, help="selected DeepPrint variant, e.g. crop_w3.8 (needed for deepprint)")
    ap.add_argument("--encoders", required=True, help="comma list of vitb,vitl,fingervit,deepprint,ctrlvit")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    man = pd.read_parquet(args.manifest)
    paths = [str(Path(args.image_root) / p) for p in man["path"]]
    ids = man["identity"].to_numpy().astype(str)
    out = Path(args.out)
    check = np.arange(0, len(paths), 9)
    weights = {"vitb": "/models/vitb", "vitl": "/models/vitl", "fingervit": "/models/fingervit",
               "ctrlvit": "/models/ctrlvit", "deepprint": "/models/deepprint/best_model.pyt"}
    stored = {"vitb": "/data/vit/emb_vitb.npy", "vitl": "/data/vit/emb_vitl.npy", "fingervit": "/data/grip/emb_fingervit.npy",
              "ctrlvit": "/data/ctrl/emb_ctrlvit.npy", "deepprint": "/data/dp/emb_deepprint.npy"}
    width = float(args.dp_variant.split("_w")[1]) if args.dp_variant else None
    summary = {"data_source": "real: D2 manifest (GRIP-1.0 real, development folds 0-4), 18,493 images",
               "rows": int(len(man)), "mode": args.mode, "dp_variant": args.dp_variant, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "batch": args.batch, "workers": args.workers, "encoders": {}}
    tag = "" if args.encoders == "vitl,fingervit" else "_" + args.encoders.replace(",", "_")
    fname = out / f"geo2_{args.mode}{tag}_summary.json"   # the ViT-L/finger-vit geometry run wrote geo2_geo_summary.json
    for enc in [e for e in args.encoders.split(",") if e]:
        model, wsha = load_model(enc, weights)
        dp = DPPrep(width) if enc == "deepprint" else None
        rec = {"weights_sha256": wsha}
        ref = np.load(stored[enc])
        t0 = time.time()
        e, _ = embed(model, enc, [paths[i] for i in check], "orig", args.batch, args.workers, dp, args.dp_variant)
        cos = np.einsum("ij,ij->i", e, ref[check])
        rec["orig_check"] = {"rows": int(len(check)), "min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())}
        if args.mode == "timing":
            rec["ms_per_image_pipeline"] = round(1000 * (time.time() - t0) / len(check), 3)
            rec["ms_per_image_network"] = round(net_ms(model, enc, args.batch), 3)
            rec["size"] = size(model, enc)
        else:
            for variant in ("pad", "crop"):
                t0 = time.time()
                e, infos = embed(model, enc, paths, variant, args.batch, args.workers, dp, args.dp_variant)
                f = out / f"emb_{enc}_{variant}.npy"
                np.save(f, e)
                rec[variant] = {"shape": list(e.shape), "seconds": round(time.time() - t0, 1), "sha256": sha256(f),
                                "selftest": selftest(e, ids),
                                "cosine_to_original_mean": float(np.einsum("ij,ij->i", e, ref).mean())}
                if variant == "crop" and "crop_by_source" not in summary:
                    summary["crop_by_source"] = crop_stats(man, infos)
                print(f"[{enc}/{variant}] done {rec[variant]}", flush=True)
        print(f"[{enc}] {rec}", flush=True)
        summary["encoders"][enc] = rec
        fname.write_text(json.dumps(summary, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
