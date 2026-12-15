"""NFIQ 2 (v2.3.0) input preparation and result collection (R3-9). Runs in the network-less CPU container.

prepare  decode every corpus image with Pillow, record its mode, size and declared resolution, convert it to 8-bit
         grey and write it as PNG declaring 500 ppi, without resampling (NFIQ 2 is defined for 500 ppi; the corpus
         records the resolution only for the NIST sources, and NFIQ 2's own resampling fails for images without a
         declared resolution). Writes /out/png/<row>.png, /out/batch_png.txt and /out/native_meta.csv. The PNG copies
         are biometric data: they stay on the server and are deleted after scoring.
collect  map the nfiq2 output back to manifest paths (/out/nfiq2_v230.csv: path, nfiq2, error) and write an
         aggregate summary (/out/nfiq2_summary.json): scored images per source, mean score per source, declared
         resolutions per source and per SD302 device code, image sizes per SD302 device code, and agreement of the
         new scores with the compilation's earlier NFIQ 2 scores (Spearman rho, CASIA-FingerprintV5 tier agreement
         and Cohen's kappa under each score's own corpus-level tertiles).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def _convert(args):
    i, src, dst = args
    from PIL import Image
    with Image.open(src) as im:
        dpi = im.info.get("dpi", (None, None))
        rec = {"row": i, "mode": im.mode, "w": im.size[0], "h": im.size[1],
               "dpi_x": None if dpi[0] is None else float(dpi[0]), "dpi_y": None if dpi[1] is None else float(dpi[1]),
               "format": im.format}
        g = im.convert("L")
        g.save(dst, format="PNG", dpi=(500, 500))
    return rec


def prepare(args) -> None:
    man = pd.read_parquet(args.manifest)
    out = Path(args.out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(Path(args.image_root) / p), str(out / "png" / f"{i}.png")) for i, p in enumerate(man["path"])]
    with ProcessPoolExecutor(args.workers) as pool:
        recs = list(pool.map(_convert, jobs, chunksize=64))
    meta = pd.DataFrame(recs).sort_values("row")
    meta["path"] = man["path"].to_numpy()
    meta.to_csv(out / "native_meta.csv", index=False)
    (out / "batch_png.txt").write_text("\n".join(f"/out/png/{i}.png" for i in range(len(man))) + "\n")
    print(f"prepared {len(meta)} images", flush=True)


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    cats = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def tiers(q: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    t1, t2 = np.quantile(q, [1 / 3, 2 / 3])
    return np.where(q <= t1, 0, np.where(q <= t2, 1, 2)), (float(t1), float(t2))


def collect(args) -> None:
    from scipy.stats import spearmanr
    out = Path(args.out)
    man = pd.read_parquet(args.manifest).reset_index(drop=True)
    meta = pd.read_csv(out / "native_meta.csv")
    res = pd.read_csv(out / "nfiq2_png_scores.csv", usecols=["Filename", "QualityScore", "OptionalError", "Resampled"])
    res["row"] = res["Filename"].str.extract(r"/(\d+)\.png$")[0].astype(int)
    res = res.set_index("row").reindex(range(len(man)))
    score = pd.to_numeric(res["QualityScore"], errors="coerce").to_numpy(dtype=float)
    err = res["OptionalError"].fillna("").astype(str).to_numpy()
    pd.DataFrame({"path": man["path"], "nfiq2": score, "error": err}).to_csv(out / "nfiq2_v230.csv", index=False)
    old = pd.read_csv(args.grip_manifest, usecols=["path", "nfiq2"], dtype=str, keep_default_na=False)
    old = man[["path"]].merge(old, on="path", how="left")
    q_old = pd.to_numeric(old["nfiq2"], errors="coerce").to_numpy(dtype=float)
    src = man["source"].astype(str).to_numpy()
    summ = {"nfiq2": "2.3.0 (commit 76b8c4e), Ubuntu 24.04 package nfiq2_2.3.0-1_ubuntu24_amd64.deb",
            "input": "8-bit grey PNG declaring 500 ppi, no resampling", "images": int(len(man)),
            "scored": int(np.isfinite(score).sum()), "resampled_any": int((res["Resampled"].fillna(0) != 0).sum()),
            "errors": {k: int(v) for k, v in pd.Series(err[~np.isfinite(score)]).str.slice(0, 90).value_counts().items()},
            "by_source": {}, "sd302_devices": {}}
    for s in np.unique(src):
        m = src == s
        dx = meta.loc[m, "dpi_x"]
        summ["by_source"][s] = {
            "images": int(m.sum()), "scored": int(np.isfinite(score[m]).sum()),
            "mean_new": float(np.nanmean(score[m])) if np.isfinite(score[m]).any() else None,
            "mean_old": float(np.nanmean(q_old[m])) if np.isfinite(q_old[m]).any() else None,
            "declared_dpi": {str(k): int(v) for k, v in dx.fillna(-1).round(0).value_counts().items()},
            "formats": {str(k): int(v) for k, v in meta.loc[m, "format"].value_counts().items()},
            "modes": {str(k): int(v) for k, v in meta.loc[m, "mode"].value_counts().items()}}
    dev = man["device"].astype(str).to_numpy()
    for d in sorted(np.unique(dev[src == "sd302"])):
        m = (src == "sd302") & (dev == d)
        sizes = (meta.loc[m, "w"].astype(str) + "x" + meta.loc[m, "h"].astype(str)).value_counts()
        summ["sd302_devices"][d] = {
            "images": int(m.sum()), "capture": sorted(set(man.loc[m, "capture"].astype(str))),
            "declared_dpi": {str(k): int(v) for k, v in meta.loc[m, "dpi_x"].fillna(-1).round(0).value_counts().items()},
            "sizes_top": {str(k): int(v) for k, v in sizes.head(5).items()}, "n_sizes": int(len(sizes)),
            "scored": int(np.isfinite(score[m]).sum()),
            "mean_new": float(np.nanmean(score[m])) if np.isfinite(score[m]).any() else None}
    both = np.isfinite(score) & np.isfinite(q_old)
    summ["agreement_all"] = {"n": int(both.sum()), "spearman": float(spearmanr(score[both], q_old[both])[0])}
    cv = (src == "casia_v5")
    bc = cv & both
    tn, cn = tiers(score[cv & np.isfinite(score)])
    to, co = tiers(q_old[cv & np.isfinite(q_old)])
    t_new = np.full(len(man), -1); t_new[cv & np.isfinite(score)] = tn
    t_old = np.full(len(man), -1); t_old[cv & np.isfinite(q_old)] = to
    summ["casia_v5"] = {"scored_new": int((cv & np.isfinite(score)).sum()), "scored_old": int((cv & np.isfinite(q_old)).sum()),
                        "cuts_new": cn, "cuts_old": co, "n_both": int(bc.sum()),
                        "spearman": float(spearmanr(score[bc], q_old[bc])[0]),
                        "tier_agreement": float(np.mean(t_new[bc] == t_old[bc])), "kappa": kappa(t_new[bc], t_old[bc])}
    (out / "nfiq2_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("scored", "agreement_all", "casia_v5")}, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "collect"])
    ap.add_argument("--manifest", default="/data/grip/manifest.parquet")
    ap.add_argument("--grip-manifest", default="/data/gripman/MANIFEST.csv")
    ap.add_argument("--image-root", default="/data/grip_real")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    prepare(args) if args.mode == "prepare" else collect(args)


if __name__ == "__main__":
    main()
