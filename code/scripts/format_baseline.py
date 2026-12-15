"""Format baseline: how well do image-format cues alone (width, height, aspect ratio, colour mode, file type) predict
each attribute under the same split protocol? Reads only image headers. Writes aggregates only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from attrleak.core import ATTRS, OTHER, load_corpus, split_groups

MANIFEST = "/data/grip/manifest.parquet"
GRIP_MANIFEST = "/data/gripman/MANIFEST.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="/data/grip_real")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    c = load_corpus(MANIFEST, GRIP_MANIFEST)
    w, h, modes, exts = [], [], [], []
    for p in c.man["path"]:
        with Image.open(Path(args.images) / p) as im:
            w.append(im.size[0]); h.append(im.size[1]); modes.append(im.mode)
        exts.append(Path(p).suffix.lower())
    w, h = np.asarray(w, float), np.asarray(h, float)
    cats = []
    for vals in (modes, exts):
        u = sorted(set(vals))
        cats.append(np.array([[v == k for k in u] for v in vals], float))
    feats = np.column_stack([w, h, w / h, np.log(w * h)] + cats)
    summary = {"distinct_sizes": int(len(set(zip(w.tolist(), h.tolist())))), "rows": []}
    for a in ATTRS:
        y = c.labels[a]
        m = y != OTHER
        summary[f"distinct_sizes_{a}"] = int(len(set(zip(w[m].tolist(), h[m].tolist()))))
    for s in range(args.seeds):
        sp = split_groups(c, 1000 + s)
        for a in ATTRS:
            y = c.labels[a]
            tr = sp["atk"][y[sp["atk"]] != OTHER]
            te = sp["tgt"][y[sp["tgt"]] != OTHER]
            sc = StandardScaler().fit(feats[tr])
            a_tr, a_te = sc.transform(feats[tr]), sc.transform(feats[te])
            lin = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(a_tr, y[tr])
            knn = KNeighborsClassifier(n_neighbors=15).fit(a_tr, y[tr])
            summary["rows"].append({"seed": s, "attr": a,
                                    "lin_ba": balanced_accuracy_score(y[te], lin.predict(a_te)),
                                    "knn_ba": balanced_accuracy_score(y[te], knn.predict(a_te))})
    (Path(args.out) / "format_baseline.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
