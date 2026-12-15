"""Time the building blocks on real data (aggregate timings only)."""
import json
import time

import numpy as np

from attrleak.core import (OTHER, cluster_attack, l2n, load_corpus, load_embeddings, probe_knn, probe_linear,
                           probe_mlp, split_groups, utility)

c = load_corpus("/data/grip/manifest.parquet", "/data/gripman/MANIFEST.csv")
sp = split_groups(c, 1000)
out = {}
for enc in ("vitb", "fingervit"):
    e = load_embeddings(enc)
    x = l2n(e - e[sp["def"]].mean(0))
    y = c.labels["src"]
    tr, te = sp["atk"], sp["tgt"]
    r = {}
    t0 = time.time(); probe_linear(x[tr], y[tr], x[te], y[te]); r["lin"] = time.time() - t0
    t0 = time.time(); probe_mlp(x[tr], y[tr], x[te], y[te], 0); r["mlp"] = time.time() - t0
    t0 = time.time(); probe_knn(x[tr], y[tr], x[te], y[te]); r["knn"] = time.time() - t0
    t0 = time.time(); cluster_attack(x[te], y[te], 0); r["kmeans"] = time.time() - t0
    t0 = time.time(); utility(x[te], c.ids[te], False); r["utility"] = time.time() - t0
    out[enc] = {k: round(v, 1) for k, v in r.items()}
    print(enc, out[enc], flush=True)
print(json.dumps(out))
