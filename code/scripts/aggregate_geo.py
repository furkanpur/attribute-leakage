"""Image-format control: macros, table rows and a CSV for the geometry-standardised re-extraction.

The control grid (run_grid.py --encoders <enc>pad,<enc>crop for all five encoders --configs raw,rp256) uses the same
splits, keys and probe seeds as the main grid, so every value is paired with the original encoder's value.
Called from aggregate.py --geo <dir>; <dir> also holds geo_summary.json of scripts/extract_geo.py (ctrl-vit, ViT-Base)
and, from v5 on, geo2_geo_summary.json and geo2_geo_deepprint_summary.json of scripts/extract_geo2.py.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:                                         # imported as a package module (tests)
    from scripts.aggregate import signed
except ImportError:                          # imported from aggregate.py run as a script
    from aggregate import signed

BASES = {"ctrlvit": "ctrl-vit", "deepprint": "DeepPrint", "vitb": "ViT-Base", "vitl": "ViT-Large", "fingervit": "finger-vit"}
VARIANTS = {"orig": "original", "pad": "padded", "crop": "cropped"}


def geometry(M, path, att: pd.DataFrame, uti: pd.DataFrame, out: Path, ATTR, CHANCE, mlpg=None) -> None:
    rows = [json.loads(ln) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for ln in open(f)]
    g = pd.DataFrame(rows)
    ga = g[g.kind == "attack"].copy()
    gu = g[g.kind == "utility"].copy()
    for col in ("lin_ba", "mlp_ba", "knn_ba"):
        ga[col] = 100 * ga[col]
    if mlpg is not None:            # the grouped-early-stopping MLP, as in the main grid
        key = list(zip(ga.enc, ga.seed, ga.erasure, ga.cfg, ga.attr))
        ga["mlp_ba"] = mlpg.loc[key].to_numpy()
    for col in ("eer", "tar_fmr01", "rank1", "hnsw_rank1"):
        gu[col] = 100 * gu[col]
    bases = {b: n for b, n in BASES.items() if f"{b}pad" in set(ga.enc)}   # v4 results hold ctrl-vit and ViT-Base only
    if ga.groupby("enc").seed.nunique().min() != 5 or len(ga.enc.unique()) != 2 * len(bases) or \
            not {"ctrlvit", "vitb"} <= set(bases):
        raise SystemExit("geometry control incomplete")
    a_all = pd.concat([att[att.enc.isin(bases)], ga], ignore_index=True)
    u_all = pd.concat([uti[uti.enc.isin(bases)], gu], ignore_index=True)
    am = a_all.groupby(["enc", "erasure", "cfg", "attr"])[["lin_ba", "mlp_ba", "knn_ba", "clu_nmi"]].mean()
    am["best_ba"] = am[["lin_ba", "mlp_ba", "knn_ba"]].max(axis=1)
    um = u_all.groupby(["enc", "erasure", "cfg"])[["eer", "tar_fmr01", "rank1", "hnsw_rank1"]].mean()

    def name(base, var):
        return base if var == "orig" else base + var

    def L(ba, a):
        c = 100 * CHANCE[a]
        return (ba - c) / (100 - c)

    recs, lines = [], []
    for base, bname in bases.items():
        for var, vname in VARIANTS.items():
            e = name(base, var)
            for era, cfg in (("none", "raw"), ("none", "rp256"), ("leace", "rp256"), ("leace_db", "rp256")):
                for a in ATTR:
                    r = am.loc[(e, era, cfg, a)]
                    recs.append({"encoder": base, "input": var, "erasure": era, "cfg": cfg, "attr": a,
                                 **{k: round(float(r[k]), 3) for k in ("lin_ba", "mlp_ba", "knn_ba", "best_ba",
                                                                       "clu_nmi")}})
            for a in ATTR:
                M.add(f"geo{base}{var}{a}best", am.loc[(e, "none", "raw", a), "best_ba"])
                M.add(f"geo{base}{var}{a}lin", am.loc[(e, "none", "raw", a), "lin_ba"])
                M.add(f"geo{base}{var}{a}knn", am.loc[(e, "none", "raw", a), "knn_ba"])
                M.add(f"geo{base}{var}{a}nmi", am.loc[(e, "none", "raw", a), "clu_nmi"], "{:.3f}")
                M.add(f"geo{base}{var}rpq{a}knn", am.loc[(e, "none", "rp256", a), "knn_ba"])
                M.add(f"geo{base}{var}db{a}lin", am.loc[(e, "leace_db", "rp256", a), "lin_ba"])
                M.add(f"geo{base}{var}db{a}knn", am.loc[(e, "leace_db", "rp256", a), "knn_ba"])
            M.add(f"geo{base}{var}eer", um.loc[(e, "none", "raw"), "eer"], "{:.2f}")
            M.add(f"geo{base}{var}tar", um.loc[(e, "none", "raw"), "tar_fmr01"])
            M.add(f"geo{base}{var}rankone", um.loc[(e, "none", "raw"), "rank1"])
            cells = [bname if var == "orig" else "", vname]
            cells += [f"{am.loc[(e, 'none', 'raw', a), 'best_ba']:.1f}" for a in ATTR]
            cells += [f"{um.loc[(e, 'none', 'raw'), 'eer']:.2f}"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
        # share of the original encoder's chance-normalised best-probe leakage that remains with each input
        for var in ("pad", "crop"):
            for a in ATTR:
                keep = L(am.loc[(name(base, var), "none", "raw", a), "best_ba"], a) / \
                    L(am.loc[(base, "none", "raw", a), "best_ba"], a)
                M.add(f"geo{base}{var}{a}keep", 100 * keep, "{:.0f}")
            # retained k-NN leakage after DB-fitted joint LEACE and RP-256, relative to RP-256 without erasure
            kr = [L(am.loc[(name(base, var), "leace_db", "rp256", a), "knn_ba"], a) /
                  L(am.loc[(name(base, var), "none", "rp256", a), "knn_ba"], a) for a in ATTR]
            M.add(f"geo{base}{var}dbknnkeepmin", 100 * min(kr), "{:.0f}")
            M.add(f"geo{base}{var}dbknnkeepmax", 100 * max(kr), "{:.0f}")
    allch = []
    for base in bases:
        ch = [abs(am.loc[(name(base, v), "none", "raw", a), "best_ba"] - am.loc[(base, "none", "raw", a), "best_ba"])
              for v in ("pad", "crop") for a in ATTR]
        M.up(f"geo{base}maxchange", max(ch), 1)
        allch += ch
    if len(bases) > 2:
        M.up("geoallmaxchange", max(allch), 1)
    oth = [abs(am.loc[(name(b, v), "none", "raw", a), "best_ba"] - am.loc[(b, "none", "raw", a), "best_ba"])
           for b in bases if b != "ctrlvit" for v in ("pad", "crop") for a in ATTR]
    M.up("geoothersmaxchange", max(oth), 1)      # encoders other than ctrl-vit
    vits = [abs(am.loc[(name(b, v), "none", "raw", a), "best_ba"] - am.loc[(b, "none", "raw", a), "best_ba"])
            for b in bases if b not in ("ctrlvit", "deepprint") for v in ("pad", "crop") for a in ATTR]
    if vits:
        M.up("geovitsmaxchange", max(vits), 1)   # the three ViTs that were not fine-tuned on fingerprints
    for b in bases:
        for v in ("pad", "crop"):
            ch = [am.loc[(name(b, v), "none", "raw", a), "best_ba"] - am.loc[(b, "none", "raw", a), "best_ba"]
                  for a in ATTR]
            M.up(f"geo{b}{v}maxchange", max(abs(c) for c in ch), 1)
            for a, c in zip(ATTR, ch):
                M.set(f"geo{b}{v}{a}change", signed(float(c), 1))
    # EER change of each encoder with each standardised input (points)
    for b in bases:
        for v in ("pad", "crop"):
            M.set(f"geo{b}{v}deer", f"{um.loc[(name(b, v), 'none', 'raw'), 'eer'] - um.loc[(b, 'none', 'raw'), 'eer']:+.2f}"
                  .replace("+", "").replace("-", "$-$"))
    (out / "generated" / "tab_geo_rows.tex").write_text("\n".join(lines[:-1]) + "\n")
    # the same table with standard deviations over splits (Supplementary Material), and the largest split SD of the
    # paired best-probe change of the three ViTs that were not fine-tuned on fingerprints
    probes = ["lin_ba", "mlp_ba", "knn_ba"]
    raw = a_all[(a_all.erasure == "none") & (a_all.cfg == "raw")]
    asd = raw.groupby(["enc", "attr"])[probes].std()
    usd = u_all[(u_all.erasure == "none") & (u_all.cfg == "raw")].groupby("enc")["eer"].std()

    def best_col(e, a):
        return am.loc[(e, "none", "raw", a), probes].astype(float).idxmax()

    def msd(m, sd, nd):
        return f"{m:.{nd}f}\\,{{\\scriptsize$\\pm${sd:.{nd}f}}}"

    sup_lines, pair_sd = [], []
    for base, bname in bases.items():
        for var, vname in VARIANTS.items():
            e = name(base, var)
            cells = [bname if var == "orig" else "", vname]
            for a in ATTR:
                c = best_col(e, a)
                cells.append(msd(am.loc[(e, "none", "raw", a), c], asd.loc[(e, a), c], 1))
            cells.append(msd(um.loc[(e, "none", "raw"), "eer"], usd.loc[e], 2))
            sup_lines.append(" & ".join(cells) + r" \\")
            if var != "orig" and base not in ("ctrlvit", "deepprint"):
                for a in ATTR:
                    s0 = raw[(raw.enc == base) & (raw.attr == a)].set_index("seed")[best_col(base, a)]
                    s1 = raw[(raw.enc == e) & (raw.attr == a)].set_index("seed")[best_col(e, a)]
                    pair_sd.append(float((s1 - s0).std(ddof=1)))
        sup_lines.append(r"\addlinespace")
    (out / "generated" / "supplement" / "sup_geo_rows.tex").write_text("\n".join(sup_lines[:-1]) + "\n")
    if pair_sd:
        M.up("geovitspairsdmax", max(pair_sd), 1)
    pd.DataFrame(recs).to_csv(out / "generated" / "geometry_control.csv", index=False)
    pd.DataFrame([{"encoder": b, "input": v, **um.loc[(name(b, v), "none", "raw")].round(3).to_dict()}
                  for b in bases for v in VARIANTS]).to_csv(out / "generated" / "geometry_control_utility.csv",
                                                           index=False)
    s = json.loads((Path(path) / "geo_summary.json").read_text())
    cb = s["crop_by_source"]
    M.add("geofgfound", 100 * min(v["foreground_found"] for v in cb.values()), "{:.0f}")
    med = [100 * v["kept_area_median"] for v in cb.values()]
    M.add("geokeptmin", min(med), "{:.0f}")
    M.add("geokeptmax", max(med), "{:.0f}")
    encs = dict(s["encoders"])
    for extra in ("geo2_geo_summary.json", "geo2_geo_deepprint_summary.json"):
        if (Path(path) / extra).exists():
            encs.update(json.loads((Path(path) / extra).read_text())["encoders"])
    rep = [v["orig_check"]["min_cosine"] for v in encs.values()]
    for b, v in encs.items():                    # mean cosine of each standardised embedding to the original one
        for var in ("pad", "crop"):
            if "cosine_to_original_mean" in v.get(var, {}):
                M.set(f"geo{b}{var}cosmean", f"{np.floor(v[var]['cosine_to_original_mean'] * 1e4) / 1e4:.4f}")
    M.set("georeprocos", f"{np.floor(min(rep) * 1e4) / 1e4:.4f}")   # a lower bound, so rounded down
    for b, v in encs.items():
        M.set(f"georeprocos{b}", f"{np.floor(v['orig_check']['min_cosine'] * 1e7) / 1e7:.7f}")
        M.add(f"georeprorows{b}", v["orig_check"]["rows"], "{:,d}")
