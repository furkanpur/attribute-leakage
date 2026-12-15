"""Aggregate-only inspection of the D2 corpus labels (runs inside the container)."""
import json
import sys

import numpy as np
import pandas as pd

d2 = pd.read_parquet("/data/d2/manifest.parquet")
grip = pd.read_csv("/data/grip/MANIFEST.csv", usecols=["path", "nfiq2", "quality_status", "subset", "exclusion"],
                   dtype=str, keep_default_na=False)
m = d2.merge(grip, on="path", how="left", validate="one_to_one")
out = {}
out["rows"] = int(len(m))
out["nfiq2_missing"] = int((m["nfiq2"].isna() | (m["nfiq2"] == "")).sum())
q = pd.to_numeric(m["nfiq2"], errors="coerce")
out["nfiq2_desc"] = q.describe().round(2).to_dict()
out["nfiq2_by_source_mean"] = q.groupby(m["source"]).mean().round(1).to_dict()
out["quality_status"] = m["quality_status"].value_counts().to_dict()
out["exclusion"] = m["exclusion"].value_counts().to_dict()
m["grp"] = m["source"] + ":" + m["subject"].astype(str)
out["subjects_by_source"] = m.groupby("source")["grp"].nunique().to_dict()
out["fingers_by_source"] = m.groupby("source")["identity"].nunique().to_dict()
sd = m[m.source == "sd302"]
devs_per_finger = sd.groupby("identity")["device"].nunique()
out["sd302_devices_per_finger_hist"] = devs_per_finger.value_counts().sort_index().to_dict()
out["sd302_capture_by_device"] = pd.crosstab(sd.device, sd.capture).to_dict()
nist = m[m.source.isin(["sd301", "sd302"])]
out["nist_capture_per_finger_hist"] = nist.groupby("identity")["capture"].nunique().value_counts().sort_index().to_dict()
out["nist_capture"] = nist["capture"].value_counts().to_dict()
out["casia_ageing_subset"] = m[m.source == "casia_ageing"]["subset"].value_counts().to_dict()
json.dump(out, sys.stdout, indent=1, default=str)
