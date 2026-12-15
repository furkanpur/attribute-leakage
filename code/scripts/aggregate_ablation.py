"""Summary of the design-choice ablations (R3-24): macros \\Rabl<factor>{cells,mean,meanabs,maxabs,flips} and a CSV.

For every factor an alternative setting is compared with a reference setting on paired cells. A cell is one
encoder x attribute x template state x probe, averaged over its splits. Probes: linear and k-NN (the probes every
input records). States: raw, RP-256, joint LEACE fitted on DEF + RP-256 and joint LEACE fitted on DEF + all targets
(DB) + RP-256; the gallery rule adds the eraser fitted on DEF + gallery (GAL) and counts the gallery images and the
queries as separate cells. The macros give the number of cells, the mean and the largest absolute change in balanced
accuracy (alternative minus reference, points) and the number of cells whose above-chance status differs (above
chance: lower end of the 95% t-interval over splits above 1/K). A factor whose inputs are missing gets "--".

Factors (alternative vs reference):
  dp        DeepPrint, the first chain (encoder deepprintorig of --dporig, run_grid.py on raw and RP-256) vs the
            selected real-image chain (encoder deepprint of --grid)
  geopad    padded input vs the original images (run_grid.py on <enc>pad of --geo vs <enc> of --grid)
  geocrop   input cropped to the detected fingerprint region (foreground crop) vs the original images (<enc>crop of
            --geo vs <enc> of --grid)
  noweight  probes without class weighting / prior division / oversampling vs the default (run_imbalance_hyper.py)
  balsub    probes trained on a class-balanced attacker subset vs the default (run_imbalance_hyper.py)
  balrand   class-balanced attacker subset vs a random attacker subset of the same size (run_imbalance_hyper.py)
  hyper     probe hyperparameters selected by grouped cross-validation on ATK vs the defaults (run_imbalance_hyper.py)
  gallery   gallery of one randomly drawn TGT image per finger (mean over draws) vs the first image (run_extra2.py)
  nfiq      the compilation's earlier QUAL labels (--grid-old) vs the labels from NFIQ 2 v2.3.0 (--grid); DeepPrint
            excluded because its embeddings changed between the two grids
  splits    the first three splits vs all five (--grid)

Called from aggregate.py --ablation as aggregate(M, out, grid=..., ...).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:                                         # imported as a package module (tests)
    from scripts.aggregate import CHANCE, signed
except ImportError:                          # imported from aggregate.py run as a script
    from aggregate import CHANCE, signed

PCT = 100.0
STATES = (("none", "raw"), ("none", "rp256"), ("leace", "rp256"), ("leace_db", "rp256"))
GAL_STATES = STATES[:3] + (("leace_gal", "rp256"),) + STATES[3:]
PROBES = ("lin", "knn")
FACTORS = ("dp", "geopad", "geocrop", "noweight", "balsub", "balrand", "hyper", "gallery", "nfiq", "splits")
KEYS = ["enc", "attr", "erasure", "cfg", "probe"]


def _load(path) -> pd.DataFrame:
    if not path or not Path(path).is_dir():
        return pd.DataFrame()
    rows = [json.loads(line) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for line in open(f)]
    return pd.DataFrame(rows)


def above(x, chance: float) -> bool:
    """Lower end of the 95% t-interval over splits above chance (False with fewer than two splits)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return False
    return bool(x.mean() - stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) > chance)


def _in_states(df: pd.DataFrame, states=STATES) -> pd.DataFrame:
    ok = np.zeros(len(df), bool)
    for era, cfg in states:
        ok |= ((df.erasure == era) & (df.cfg == cfg)).to_numpy()
    return df[ok]


def _grid_long(g: pd.DataFrame) -> pd.DataFrame:
    """Attack records of run_grid.py as long rows (enc, seed, attr, erasure, cfg, probe, ba in points)."""
    if g.empty:
        return pd.DataFrame(columns=KEYS + ["seed", "ba"])
    a = _in_states(g[g.kind == "attack"])
    parts = [a[["enc", "seed", "attr", "erasure", "cfg"]].assign(probe=p, ba=PCT * a[f"{p}_ba"].astype(float))
             for p in PROBES]
    return pd.concat(parts, ignore_index=True)


def compare(ref: pd.DataFrame, alt: pd.DataFrame, keys=KEYS, chance=None) -> pd.DataFrame:
    """Per-cell mean change (alt - ref, points) and above-chance status of both, on the cells present in both.

    `chance` overrides the chance level 1/K of some attributes (dict attr -> probability)."""
    chance = {**CHANCE, **(chance or {})}
    if ref.empty or alt.empty:
        return pd.DataFrame()
    r = ref.groupby(keys).ba.apply(list)
    a = alt.groupby(keys).ba.apply(list)
    common = r.index.intersection(a.index)
    rows = []
    for k in common:
        kk = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        ch = PCT * chance[kk["attr"]]
        rows.append({**kk, "n_ref": len(r[k]), "n_alt": len(a[k]), "ref": float(np.mean(r[k])),
                     "alt": float(np.mean(a[k])), "change": float(np.mean(a[k]) - np.mean(r[k])),
                     "above_ref": above(r[k], ch), "above_alt": above(a[k], ch)})
    return pd.DataFrame(rows)


def _dp(grid: pd.DataFrame, dporig: pd.DataFrame) -> pd.DataFrame:
    new = grid[grid.enc == "deepprint"]
    old = dporig[dporig.enc == "deepprintorig"].assign(enc="deepprint") if not dporig.empty else dporig
    return compare(new, old)            # reference: the selected chain of the article


def _geo(grid: pd.DataFrame, geo: pd.DataFrame, suffix: str) -> pd.DataFrame:
    if geo.empty:
        return pd.DataFrame()
    g = geo[geo.enc.str.endswith(suffix)].copy()
    g["enc"] = g.enc.str[: -len(suffix)]
    return compare(grid[grid.enc.isin(set(g.enc))], g)


def _c2a(c2a: pd.DataFrame) -> dict:
    if c2a.empty:
        return {}
    w = _in_states(c2a[c2a.kind == "imb_weight"])
    s = _in_states(c2a[c2a.kind == "imb_sub"])
    h = _in_states(c2a[(c2a.kind == "hyp") & c2a.probe.isin(PROBES)]) if "probe" in c2a else pd.DataFrame()
    base = ["enc", "seed", "attr", "erasure", "cfg"]

    def long(df, cols):
        if df.empty:
            return pd.DataFrame(columns=KEYS + ["seed", "ba"])
        return pd.concat([df[base].assign(probe=p, ba=PCT * df[c].astype(float)) for p, c in cols.items()],
                         ignore_index=True)

    out = {}
    if not w.empty:
        dflt = long(w, {"lin": "lin_bal", "knn": "knn_prior"})
        out["noweight"] = compare(dflt, long(w, {"lin": "lin_unbal", "knn": "knn_noprior"}))
        if not s.empty:
            out["balsub"] = compare(dflt, long(s, {"lin": "lin", "knn": "knn"}))
            if {"rand_lin", "rand_knn"} <= set(s.columns):   # balancing at equal size: same-size random subset
                out["balrand"] = compare(long(s, {"lin": "rand_lin", "knn": "rand_knn"}),
                                         long(s, {"lin": "lin", "knn": "knn"}))
    if not h.empty:
        hd = h[base].assign(probe=h.probe.to_numpy(), ba=PCT * h.ba_default.astype(float))
        ht = h[base].assign(probe=h.probe.to_numpy(), ba=PCT * h.ba_tuned.astype(float))
        out["hyper"] = compare(hd, ht)
    return out


def _gallery(c2b: pd.DataFrame, chance=None) -> pd.DataFrame:
    if c2b.empty or "rg_leak" not in set(c2b.kind):
        return pd.DataFrame()
    lk = _in_states(c2b[c2b.kind == "rg_leak"], GAL_STATES)
    base = ["enc", "seed", "draw", "attr", "erasure", "cfg"]
    parts = []
    for p in PROBES:
        for st in ("gal", "qry"):
            parts.append(lk[base + ["k_gal"]].assign(probe=f"{p}_{st}", ba=PCT * lk[f"{p}_{st}"].astype(float)))
    d = pd.concat(parts, ignore_index=True)
    # a gallery subset with fewer than two classes has no balanced accuracy to compare
    bad = d[d.probe.str.endswith("_gal") & (d.k_gal < 2)][["enc", "attr", "erasure", "cfg", "probe"]].drop_duplicates()
    if not bad.empty:
        d = d.merge(bad.assign(_bad=1), on=["enc", "attr", "erasure", "cfg", "probe"], how="left")
        d = d[d._bad.isna()].drop(columns="_bad")
    first = d[d.draw == "first"]
    rnd = d[d.draw != "first"].groupby(["enc", "seed", "attr", "erasure", "cfg", "probe"]).ba.mean().reset_index()
    return compare(first, rnd, chance=chance)


def _nfiq(grid: pd.DataFrame, grid_old: pd.DataFrame) -> pd.DataFrame:
    if grid_old.empty:
        return pd.DataFrame()
    q = lambda df: df[(df.attr == "qual") & (df.enc != "deepprint")]   # noqa: E731
    return compare(q(grid), q(grid_old))          # reference: the v2.3.0 labels of the article


def _splits(grid: pd.DataFrame) -> pd.DataFrame:
    if grid.empty or grid.seed.nunique() < 4:
        return pd.DataFrame()
    first = sorted(grid.seed.unique())[:3]
    return compare(grid, grid[grid.seed.isin(first)])    # reference: all five splits


def aggregate(M, out, grid=None, geo=None, dporig=None, grid_old=None, c2a=None, c2b=None) -> dict:
    """Write the abl macros and generated/supplement/ablation_cells.csv; returns the per-factor cell tables."""
    g = _grid_long(_load(grid))
    res = {"dp": _dp(g, _grid_long(_load(dporig)))}
    geo_l = _grid_long(_load(geo))
    res["geopad"] = _geo(g, geo_l, "pad")
    res["geocrop"] = _geo(g, geo_l, "crop")
    res.update(_c2a(_load(c2a)))
    c2b_df = _load(c2b)
    res["gallery"] = _gallery(c2b_df)
    # the device code misses one of its ten codes on the queries: status under the other uniform reference, 1/(K-1)
    galt = _gallery(c2b_df, chance={"dev": 1 / 9})
    if galt is not None and not galt.empty:
        M.add("ablgalleryflipsalt", int((galt.above_ref != galt.above_alt).sum()), "{:d}")
    res["nfiq"] = _nfiq(g, _grid_long(_load(grid_old)))
    res["splits"] = _splits(g)
    dp = res["dp"]
    if dp is not None and not dp.empty:   # the first DeepPrint chain on raw embeddings: larger of the two probes
        for a in ("src", "dev", "imp", "qual"):
            sel = dp[(dp.attr == a) & (dp.erasure == "none") & (dp.cfg == "raw")]
            if len(sel):
                M.add(f"abldporig{a}max", float(sel.alt.max()), "{:.1f}")
                M.add(f"abldpsel{a}max", float(sel.ref.max()), "{:.1f}")
    # ctrl-vit's device-code k-NN cell after DB-fitted LEACE and RP-256 with all, random and balanced attacker rows
    bs, br = res.get("balsub"), res.get("balrand")
    if bs is not None and br is not None and not bs.empty and not br.empty:
        cell = dict(enc="ctrlvit", attr="dev", erasure="leace_db", cfg="rp256", probe="knn")
        pick = lambda d: d[np.logical_and.reduce([d[k] == v for k, v in cell.items()])]   # noqa: E731
        if len(pick(bs)) == 1 and len(pick(br)) == 1:
            M.add("ablctrldevdbknnall", float(pick(bs).ref.iloc[0]), "{:.1f}")
            M.add("ablctrldevdbknnbal", float(pick(bs).alt.iloc[0]), "{:.1f}")
            M.add("ablctrldevdbknnrand", float(pick(br).ref.iloc[0]), "{:.1f}")
    frames = []
    for f in FACTORS:
        d = res.get(f, pd.DataFrame())
        if d is None or d.empty:
            for nm in ("cells", "mean", "meanabs", "maxabs", "flips"):
                M.set(f"abl{f}{nm}", "--")
            continue
        M.add(f"abl{f}cells", len(d), "{:d}")
        M.set(f"abl{f}mean", signed(float(d.change.mean()), 1))
        M.add(f"abl{f}meanabs", abs(float(d.change.mean())), "{:.1f}")   # size of the mean change, for prose
        M.up(f"abl{f}maxabs", float(d.change.abs().max()), 1)
        M.add(f"abl{f}flips", int((d.above_ref != d.above_alt).sum()), "{:d}")
        frames.append(d.assign(factor=f))
    if frames:
        sup = Path(out) / "generated" / "supplement"
        sup.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True)[["factor"] + KEYS + ["n_ref", "n_alt", "ref", "alt", "change",
                                                                 "above_ref", "above_alt"]].to_csv(
            sup / "ablation_cells.csv", index=False, float_format="%.3f")
    return res
