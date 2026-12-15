"""Aggregate corpus statistics for the data table (counts only)."""
import json
import sys

import numpy as np

from attrleak.core import ATTRS, OTHER, load_corpus

c = load_corpus("/data/grip/manifest.parquet", "/data/gripman/MANIFEST.csv")
out = {"images": len(c.ids), "fingers": int(len(np.unique(c.ids))), "qual_cuts": c.qual_cuts}
src = c.labels["src"]
out["per_source"] = {s: {"images": int((src == s).sum()), "fingers": int(len(np.unique(c.ids[src == s]))),
                         "groups": int(len(np.unique(c.groups[src == s]))),
                         "nfiq2_mean": float(np.nanmean(c.nfiq2[src == s])),
                         "nfiq2_n": int(np.isfinite(c.nfiq2[src == s]).sum())} for s in np.unique(src)}
for a in ATTRS:
    y = c.labels[a]
    m = y != OTHER
    cls, cnt = np.unique(y[m], return_counts=True)
    out[a] = {"images": int(m.sum()), "fingers": int(len(np.unique(c.ids[m]))), "classes": dict(zip(cls.tolist(), cnt.tolist()))}
m = c.labels["qual"] != OTHER
out["qual_nfiq2"] = {"mean": float(c.nfiq2[m].mean()), "sd": float(c.nfiq2[m].std()),
                     "min": float(c.nfiq2[m].min()), "max": float(c.nfiq2[m].max())}
out["groups_total"] = int(len(np.unique(c.groups)))
json.dump(out, sys.stdout, indent=1)
