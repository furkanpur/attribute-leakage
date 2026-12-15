"""Excerpt of src/ijiss_btp/eval/stats.py (source repository commit 75b1a86): only the functions the control-encoder
training script imports (make_pairs, eer), copied verbatim. The full module belongs to a separate,
unpublished project and is not part of this repository."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ijiss_btp.eval.metrics import compute_eer


def make_pairs(rows: np.ndarray, ids: np.ndarray, rng: np.random.Generator, n_imp: int = 200_000):
    """All within-identity pairs among `rows` plus `n_imp` random cross-identity pairs."""
    rows = np.asarray(rows)
    ids = np.asarray(ids)
    if len(np.unique(ids[rows])) < 2:
        raise ValueError("make_pairs needs rows from at least two identities")
    gen: list[tuple[int, int]] = []
    for _, g in pd.DataFrame({"r": rows, "l": ids[rows]}).groupby("l"):
        rr = g["r"].to_numpy()
        for i in range(len(rr)):
            for j in range(i + 1, len(rr)):
                gen.append((int(rr[i]), int(rr[j])))
    chunks, total = [], 0
    while total < n_imp:
        a = rng.choice(rows, size=2 * n_imp)
        b = rng.choice(rows, size=2 * n_imp)
        keep = ids[a] != ids[b]
        chunk = np.stack([a[keep], b[keep]], 1)
        chunks.append(chunk)
        total += len(chunk)
    imp = np.concatenate(chunks)[:n_imp]
    return np.array(gen, dtype=np.int64).reshape(-1, 2), imp


def eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    return compute_eer(genuine, impostor)[0]

