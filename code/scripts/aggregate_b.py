"""Revision aggregates: NFIQ 2 v2.3.0 run, DeepPrint variant selection, GPU timing and model sizes.

Inputs are aggregate JSON files copied from the server (no image-level data):
  <nfiq>/nfiq2_summary.json                  scripts/nfiq2_prepare.py collect
  <dp>/dp_selection.json, dp_extract_summary.json   scripts/select_deepprint.py, scripts/extract_deepprint.py
  <geo2>/geo2_geo_summary.json, geo2_geo_deepprint_summary.json, geo2_timing_<encoders>_summary.json   extract_geo2.py
  <geo2>/model_sizes.json   scripts/model_sizes.py
Every part is optional, so the manuscript builds while runs are pending. Macros carry the prefix "b".
Writes generated/supplement/tab_s_nfiq_rows.tex, tab_s_sd302_rows.tex, tab_s_dpvariants_rows.tex.
"""
from __future__ import annotations

import json
from pathlib import Path

try:
    from scripts.aggregate import ENC, ENC_NAME, SRC_NAME
except ImportError:  # run as a script from code/scripts
    from aggregate import ENC, ENC_NAME, SRC_NAME

SRC_ORDER = ["casia_v5", "polyu_cross", "sd302", "sd301", "casia_ageing", "uareu", "crossmatch", "fvc2002", "fvc2000"]
CAPTURE = {"roll": "rolled", "plain": "plain", "slap": "slap segment"}
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _read(path: Path):
    return json.loads(path.read_text()) if path and path.exists() else None


def _variant_name(v: str) -> str:
    if v == "orig":
        return "first chain (synthetic-image)"
    geom, w = v.split("_w")
    return f"{'whole image' if geom == 'whole' else 'foreground crop'}, width {w}"


def nfiq(s: dict, out: Path, M) -> None:
    M.set("bnfiqversion", "2.3.0")
    M.set("bnfiqcommit", s["nfiq2"].split("commit ")[1].split(")")[0])
    M.add("bnfiqimages", s["images"], "{:,d}")
    M.add("bnfiqscored", s["scored"], "{:,d}")
    M.add("bnfiqfailed", s["images"] - s["scored"], "{:,d}")
    g = s["sd302_devices"]["G"]
    M.add("bnfiqfaileddevg", g["images"] - g["scored"], "{:,d}")
    M.add("bnfiqrhoall", s["agreement_all"]["spearman"], "{:.2f}")
    M.add("bnfiqnall", s["agreement_all"]["n"], "{:,d}")
    cv = s["casia_v5"]
    M.add("bnfiqrhocasia", cv["spearman"], "{:.2f}")
    M.add("bnfiqtieragree", 100 * cv["tier_agreement"], "{:.1f}")
    M.add("bnfiqkappa", cv["kappa"], "{:.2f}")
    M.add("bnfiqncasia", cv["n_both"], "{:,d}")
    for i, k in enumerate(("lo", "hi")):
        M.add(f"bnfiqcut{k}new", cv["cuts_new"][i], "{:.0f}")
        M.add(f"bnfiqcut{k}old", cv["cuts_old"][i], "{:.0f}")
    rows = []
    for src in SRC_ORDER:
        b = s["by_source"][src]
        dpi = ", ".join(("none" if float(k) < 0 else f"{float(k):g}") for k in sorted(b["declared_dpi"], key=float))
        rows.append(f"{SRC_NAME[src]} & {'/'.join(sorted(b['formats']))} & {dpi} & {b['images']:,d} & {b['scored']:,d} & "
                    f"{b['mean_old']:.1f} & {b['mean_new']:.1f} \\\\\n")
    (out / "tab_s_nfiq_rows.tex").write_text("".join(rows))
    rows = []
    for dev in sorted(s["sd302_devices"]):
        d = s["sd302_devices"][dev]
        if d["n_sizes"] == 1:
            size = next(iter(d["sizes_top"])).replace("x", "\\,\\texttimes\\,")
        else:   # slap segments: one width, a height that varies between images (n_sizes distinct sizes)
            widths = {k.split("x")[0] for k in d["sizes_top"]}
            if len(widths) != 1:
                raise SystemExit(f"SD302 device {dev}: sizes of more than one width")
            size = f"{widths.pop()}\\,\\texttimes\\,varying ({d['n_sizes']} sizes)"
        dpi = "/".join(f"{float(k):g}" for k in d["declared_dpi"])
        rows.append(f"{dev} & {'/'.join(CAPTURE[c] for c in d['capture'])} & {d['images']:,d} & {size} & {dpi} & "
                    f"{SD302_RELEASE.get(dev, '--')} & {d['scored']:,d} & {d['mean_new']:.1f} \\\\\n")
    (out / "tab_s_sd302_rows.tex").write_text("".join(rows))
    dpis = {k for d in s["sd302_devices"].values() for k in d["declared_dpi"]}
    M.set("bsdthreedpi", "/".join(f"{float(k):g}" for k in sorted(dpis, key=float)))
    M.add("bsdthreendev", len(s["sd302_devices"]), "{:d}")


def deepprint(sel: dict, ext: dict | None, out: Path, M) -> None:
    v = sel["selected"]
    geom, w = v.split("_w")
    M.set("bdpselected", _variant_name(v))
    M.set("bdpselgeom", "whole image" if geom == "whole" else "foreground crop")
    M.set("bdpselwidth", w)
    M.add("bdpseldefeer", sel["split0_def_eer"][v], "{:.2f}")
    means = sel["means"]
    for name, key in (("sel", v), ("orig", "orig")):
        for k in ("def_eer", "tgt_eer", "tgt_rank1", "tgt_tar_fmr01"):
            M.add(f"bdp{name}mean{k.replace('_', '').replace('01', 'zeroone').replace('1', 'one')}", means[key][k],
                  "{:.2f}" if k.endswith("eer") else "{:.1f}")
    M.add("bdpncand", len([k for k in means if k != "orig"]), "{:d}")
    M.set("bdpncandword", NUM[len([k for k in means if k != "orig"])])
    rows = []
    order = sorted([k for k in means if k != "orig"], key=lambda k: (k.split("_w")[0] != "whole", float(k.split("_w")[1])))
    for k in order + ["orig"]:
        r = [x for x in sel["rows"] if x["variant"] == k]
        s0 = [x for x in r if x["seed"] == 0][0]
        mark = "$^{\\ast}$" if k == v else ""
        rows.append(f"{_variant_name(k)}{mark} & {s0['def_eer']:.2f} & {means[k]['def_eer']:.2f} & {means[k]['tgt_eer']:.2f} & "
                    f"{means[k]['tgt_rank1']:.1f} & {means[k]['tgt_tar_fmr01']:.1f} \\\\\n")
    (out / "tab_s_dpvariants_rows.tex").write_text("".join(rows))
    if ext:
        M.add("bdpreprocosmin", ext["orig_check"]["min_cosine"], "{:.6f}")
        M.add("bdpreprorows", ext["orig_check"]["rows"], "{:,d}")


# How NIST released each SD302 device code (NIST TN 2007, Sec. 4): U, V and R were captured at 1000 ppi and the
# corpus holds NIST's 500-ppi downsampled versions; the challenger devices C, E and G are released as returned by the
# device, without resampling; the other auxiliary devices capture at 500 ppi.
SD302_RELEASE = {"U": "1,000 (downsampled)", "V": "1,000 (downsampled)", "R": "1,000 (downsampled)",
                 "C": "as returned", "E": "as returned", "G": "as returned",
                 "K": "500", "M": "500", "P": "500", "S": "500"}


def sizes(sz: dict, M) -> None:
    """Parameters (millions) and layers per encoder; DeepPrint counts its embedding path only."""
    for enc, rec in sz.items():
        p = rec["parameters"]
        M.add(f"bparams{enc}", p / 1e6, "{:,.1f}")    # one decimal for every encoder, as in the tables
        M.add(f"blayers{enc}", rec["layers"], "{:d}")
        if "hidden_size" in rec:
            M.add(f"bwidth{enc}", rec["hidden_size"], "{:,d}")
            M.add(f"bregisters{enc}", rec.get("registers", 0), "{:d}")
    if "parameters_checkpoint" in sz.get("deepprint", {}):
        M.add("bparamsdeepprintckpt", sz["deepprint"]["parameters_checkpoint"] / 1e6, "{:,.1f}")


def geo2(timing: dict | None, M, have_sizes: bool = False) -> None:
    """GPU extraction time per image (the reproduction checks of the geometry inputs are in aggregate_geo.py)."""
    if not timing:
        return
    for enc, rec in timing["encoders"].items():
        M.add(f"btime{enc}pipe", rec["ms_per_image_pipeline"], "{:.1f}")
        M.add(f"btime{enc}net", rec["ms_per_image_network"], "{:.2f}")
    if not have_sizes:
        sizes({e: r["size"] for e, r in timing["encoders"].items()}, M)
    M.set("btimegpu", timing["gpu"].replace("NVIDIA GeForce ", ""))
    M.add("btimebatch", timing["batch"], "{:d}")
    M.add("btimeworkers", timing["workers"], "{:d}")


def aggregate(nfiq_dir: Path | None, dp_dir: Path | None, geo2_dir: Path | None, out: Path, M) -> None:
    sup = out / "generated" / "supplement"
    sup.mkdir(parents=True, exist_ok=True)
    s = _read(nfiq_dir / "nfiq2_summary.json") if nfiq_dir else None
    if s:
        nfiq(s, sup, M)
    sel = _read(dp_dir / "dp_selection.json") if dp_dir else None
    if sel:
        deepprint(sel, _read(dp_dir / "dp_extract_summary.json"), sup, M)
    if geo2_dir:
        tim = sorted(geo2_dir.glob("geo2_timing*_summary.json"))   # extract_geo2.py --mode timing names the file by encoders
        sz = _read(geo2_dir / "model_sizes.json")                   # scripts/model_sizes.py (CPU, from the checkpoints)
        if sz:
            sizes(sz, M)
        geo2(_read(tim[-1]) if tim else None, M, have_sizes=bool(sz))


if __name__ == "__main__":
    import argparse
    try:
        from scripts.aggregate import Macros
    except ImportError:
        from aggregate import Macros
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfiq", type=Path)
    ap.add_argument("--dp", type=Path)
    ap.add_argument("--geo2", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    M = Macros()
    aggregate(a.nfiq, a.dp, a.geo2, a.out, M)
    print(M.tex())
