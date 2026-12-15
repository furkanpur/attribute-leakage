"""Excerpt of scripts/data/extract_grip.py (source repository commit 75b1a86): only the functions the control-encoder
training script imports (sha256_file, software_versions, environment), copied verbatim. The full module belongs to a separate,
unpublished project and is not part of this repository."""
from __future__ import annotations

import hashlib
import importlib
import os
import platform
import re
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def software_versions() -> dict:
    v: dict = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "pyarrow", "PIL", "cv2", "torch", "torchvision", "transformers", "safetensors",
                "tokenizers", "huggingface_hub", "torchmetrics"):
        try:
            v[mod] = importlib.import_module(mod).__version__
        except Exception:
            v[mod] = None
    try:
        import torch
        v["cuda_runtime"] = torch.version.cuda
        v["cudnn"] = torch.backends.cudnn.version()
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        v["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        v["matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception:
        pass
    try:
        m = re.search(r"Kernel Module.*?\s(\d+\.\d+(?:\.\d+)*)\s", Path("/proc/driver/nvidia/version").read_text())
        v["nvidia_driver"] = m.group(1) if m else None
    except OSError:
        v["nvidia_driver"] = None
    try:
        import flx
        root = Path(flx.__file__).parent
        h = hashlib.sha256()
        for p in sorted(root.rglob("*.py")):
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
        v["flx_tree_sha256"] = h.hexdigest()
    except Exception:
        v["flx_tree_sha256"] = None
    return v


def environment() -> dict:
    return {k: os.environ.get(f"CANVEC_{k.upper()}") for k in ("git_sha", "image", "image_id")}

