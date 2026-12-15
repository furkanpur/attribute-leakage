"""Parameter and layer counts of the five encoders, from their checkpoints (R3-12). CPU only, no data needed.

Runs in the extraction image without network access, with the checkpoints and the flx checkout mounted read-only
(the mounts of runs/geo2.sh). Layers: transformer blocks (config num_hidden_layers) for the ViTs; convolution and
linear layers for DeepPrint. Writes /out/model_sizes.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.extract_geo2 import size


def main() -> None:
    weights = {"vitb": "/models/vitb", "vitl": "/models/vitl", "fingervit": "/models/fingervit",
               "ctrlvit": "/models/ctrlvit", "deepprint": "/models/deepprint/best_model.pyt"}
    out = {}
    for enc in weights:
        model, wsha = _load_cpu(enc, weights)
        out[enc] = {"weights_sha256": wsha, **size(model, enc)}
        print(enc, out[enc], flush=True)
        del model
    Path("/out/model_sizes.json").write_text(json.dumps(out, indent=1))


def _load_cpu(enc, weights):
    from transformers import AutoModel
    from scripts.extract_geo import sha256
    if enc == "deepprint":
        from flx.models.deep_print_arch import DeepPrint_TexMinu
        model = DeepPrint_TexMinu(8000, 256, 256)
        model.load_state_dict(torch.load(weights[enc], map_location="cpu", weights_only=True)["model_state_dict"])
        return model.eval(), sha256(Path(weights[enc]))
    return AutoModel.from_pretrained(weights[enc]).eval(), sha256(Path(weights[enc]) / "model.safetensors")


if __name__ == "__main__":
    main()
