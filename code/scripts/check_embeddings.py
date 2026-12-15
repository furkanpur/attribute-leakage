"""Integrity check of the stored embedding matrices: finite values and unit row norms (aggregates only)."""
import json
import numpy as np
from attrleak.core import ENCODERS, load_embeddings

out = {}
for name in ENCODERS:
    x = load_embeddings(name)
    n = np.linalg.norm(x, axis=1)
    out[name] = {"shape": list(x.shape), "finite": bool(np.isfinite(x).all()),
                 "norm_min": float(n.min()), "norm_max": float(n.max()),
                 "max_abs": float(np.abs(x).max())}
print(json.dumps(out, indent=1))
