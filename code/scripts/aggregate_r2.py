"""Second-round revision analyses: macros and Supplementary tables.

Inputs (one directory, results/r2_v5): fitsize/, dupsens/ and inlpbal/ (scripts/r2_extra.py), grid/ and mlpg/
(run_grid.py and run_mlp_grouped.py on the encoder dinov2b) and dinov2b_summary.json (scripts/r2_extract_dinov2.py).
References: the main grid (--grid) and its grouped-MLP values (--mlp-grouped).

  fitsize  macros \\Rfs<fit>{nmin,nmax,frac,<probe>red,<probe>redctrlvit} with fit in tenth, quarter, half, full, rand,
           sub (10/25/50/100% of the DEF units, random units of the balanced subset's size, source-balanced subset);
           red = reduction of the chance-normalised leakage L of RP-256 templates on the target fingers relative to no
           erasure (L from split means per encoder and attribute, reductions averaged over the 20 combinations);
           \\Rfssubminusrandlin{,maxabs}: balanced minus random subset of the same size (linear, points);
           \\Rfs<fit>eerctrlvit: ctrl-vit's EER of the erased templates; \\Rfs<fit>eerchange: mean EER change against
           the DEF fit of the grid over encoders (points); tab_s_fitsize_rows.tex.
  dupsens  macros \\Rds...: images dropped per split and pooled (PolyU count and share), largest change of the probes;
           tab_s_dupsens_rows.tex.
  overlap  macros \\Rovpersons..., \\Rxlink... from splits/partitions.csv and ctrlvit_train/train_list.csv.
  dinov2b  macros \\Rdino...: best-probe balanced accuracy and EER of ctrl-vit's backbone before fine-tuning, and the
           paired comparison with ctrl-vit in the design-choice format of aggregate_ablation.py (\\Rablident...).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:                                         # imported as a package module (tests)
    from scripts.aggregate import CHANCE, ENC_NAME, ENC_ORDER, SUBJECT_SOURCES, signed, word
    from scripts.aggregate_ablation import STATES, _grid_long, _load, compare
    from scripts.aggregate_c2b import NUMWORD
except ImportError:                          # imported from aggregate.py run as a script
    from aggregate import CHANCE, ENC_NAME, ENC_ORDER, SUBJECT_SOURCES, signed, word
    from aggregate_ablation import STATES, _grid_long, _load, compare
    from aggregate_c2b import NUMWORD

PCT = 100.0
ATTRS = ("src", "dev", "imp", "qual")
FITS = (("def10", "tenth", "10\\% of the DEF units"), ("def25", "quarter", "25\\% of the DEF units"),
        ("def50", "half", "50\\% of the DEF units"), ("def", "full", "All DEF units"),
        ("defrand", "rand", "Random units, size of the balanced subset"),
        ("defsub", "sub", "Source-balanced subset"))
PROBES = ("lin", "mlp", "knn")


def L(ba_pct: float, a: str) -> float:
    k = CHANCE[a]
    return (ba_pct / PCT - k) / (1 - k)


def _ref(grid: pd.DataFrame, mlpg: pd.DataFrame) -> pd.DataFrame:
    """Split-mean balanced accuracy (points) of the main grid per (enc, erasure, cfg, attr, probe); MLP grouped."""
    a = grid[grid.kind == "attack"]
    parts = [a[["enc", "seed", "erasure", "cfg", "attr"]].assign(probe=p, ba=PCT * a[f"{p}_ba"].astype(float))
             for p in ("lin", "knn")]
    if not mlpg.empty:
        m = mlpg[mlpg.kind == "mlp_grouped"]
        parts.append(m[["enc", "seed", "erasure", "cfg", "attr"]].assign(probe="mlp", ba=PCT * m.ba.astype(float)))
    return pd.concat(parts, ignore_index=True)


def fitsize(M, d: pd.DataFrame, ref: pd.DataFrame, grid_u: pd.DataFrame, sup: Path) -> None:
    fits = d[d.kind == "fs_fit"]
    pr = d[d.kind == "fs_probe"]
    encs = [e for e in ENC_ORDER if e in set(pr.enc)]
    mean = {}
    for p in PROBES:
        g = pr.groupby(["enc", "fit", "attr"])[p].mean() * PCT
        for k, v in g.items():
            mean[(k[0], k[1], k[2], p)] = float(v)
    r0 = ref[(ref.erasure == "none") & (ref.cfg == "rp256")].groupby(["enc", "attr", "probe"]).ba.mean()
    # reproduction: the DEF fit equals the grid's DEF-fitted joint LEACE (same split, key and eraser)
    rl = ref[(ref.erasure == "leace") & (ref.cfg == "rp256")].groupby(["enc", "seed", "attr", "probe"]).ba.mean()
    full = pr[pr.fit == "def"]
    diffs = [abs(PCT * r[p] - rl[(r.enc, r.seed, r.attr, p)]) for _, r in full.iterrows() for p in ("lin", "knn")
             if (r.enc, r.seed, r.attr, p) in rl.index]
    # identity utility of the erased RP-256 templates; reference: the grid's DEF-fitted joint LEACE
    ug = grid_u[(grid_u.erasure == "leace") & (grid_u.cfg == "rp256")]
    u0 = {e: PCT * float(ug[ug.enc == e].eer.mean()) for e in encs}
    fe = fits[fits.fit == "def"].set_index(["enc", "seed"]).eer
    ue = ug.set_index(["enc", "seed"]).eer
    diffs += [abs(PCT * (fe[k] - ue[k])) for k in fe.index if k in ue.index]
    M.add("fsreprodiff", max(diffs) if diffs else float("nan"), "{:.2f}")
    rows = []
    for fit, nm, label in FITS:
        f = fits[fits.fit == fit]
        n = f.groupby("seed").n_fit.first()
        M.add(f"fs{nm}nmin", int(n.min()), "{:,d}")
        M.add(f"fs{nm}nmax", int(n.max()), "{:,d}")
        M.add(f"fs{nm}frac", PCT * float(f.frac_def.mean()), "{:.0f}")
        reds = {}
        for p in PROBES:
            red = {(e, a): 100 * (1 - L(mean[(e, fit, a, p)], a) / L(r0[(e, a, p)], a)) for e in encs for a in ATTRS}
            reds[p] = float(np.mean(list(red.values())))
            M.add(f"fs{nm}{p}red", reds[p], "{:.0f}")
            M.add(f"fs{nm}{p}redctrlvit", float(np.mean([red[("ctrlvit", a)] for a in ATTRS])), "{:.0f}")
        ctrl = float(np.mean([100 * (1 - L(mean[("ctrlvit", fit, a, "lin")], a) / L(r0[("ctrlvit", a, "lin")], a))
                              for a in ATTRS]))
        eer = PCT * f[f.enc == "ctrlvit"].eer.mean()
        M.add(f"fs{nm}eerctrlvit", eer, "{:.2f}")
        ce = PCT * f[f.enc == "ctrlvit"].eer                    # range over the splits
        M.add(f"fs{nm}eerctrlvitmin", float(ce.min()), "{:.1f}")
        M.add(f"fs{nm}eerctrlvitmax", float(ce.max()), "{:.1f}")
        M.add(f"fs{nm}eerchange", float(np.mean([PCT * f[f.enc == e].eer.mean() - u0[e] for e in encs])), "{:.1f}")
        rng = f"{int(n.min()):,}" if n.min() == n.max() else f"{int(n.min()):,}--{int(n.max()):,}"
        tmr = PCT * f[f.enc == "ctrlvit"].tar_fmr01.mean()
        r1 = PCT * f[f.enc == "ctrlvit"].rank1.mean()
        rows.append(f"{label} & {rng} & {reds['lin']:.0f} & {reds['mlp']:.0f} & {reds['knn']:.0f} & {ctrl:.0f} & "
                    f"{eer:.2f} & {tmr:.1f} & {r1:.1f} \\\\")
    fitsize_regime(M, fits)
    sub_minus = [mean[(e, "defsub", a, "lin")] - mean[(e, "defrand", a, "lin")] for e in encs for a in ATTRS]
    M.set("fssubminusrandlin", signed(float(np.mean(sub_minus)), 1))
    M.up("fssubminusrandlinmaxabs", float(np.max(np.abs(sub_minus))), 1)
    rand_minus = [mean[(e, "defrand", a, "lin")] - mean[(e, "def", a, "lin")] for e in encs for a in ATTRS]
    M.set("fsrandminusfulllin", signed(float(np.mean(rand_minus)), 1))
    (sup / "tab_s_fitsize_rows.tex").write_text("\n".join(rows) + "\n")
    pr.assign(**{p: PCT * pr[p] for p in PROBES}).to_csv(sup / "fitsize.csv", index=False, float_format="%.4f")


NEAR_D = (0.9, 1.3)   # band of fit size n over embedding dimension d in which the eraser damages identity most


def fitsize_regime(M, fits: pd.DataFrame) -> None:
    """Identity damage of small LEACE fits against the ratio of the fit size n to the embedding dimension d.

    Per split, each partial fit is compared with the fit on all of DEF of the same encoder and split. LEACE whitens
    with a pseudo-inverse of the fit's covariance, so directions without variance (n < d) are dropped, while for n
    close to d the smallest kept eigenvalues are tiny and badly estimated."""
    base = fits[fits.fit == "def"].set_index(["enc", "seed"])
    f = fits[fits.fit != "def"].copy()
    key = list(zip(f.enc, f.seed))
    f["rel"] = f.eer.to_numpy() / base.loc[key, "eer"].to_numpy() - 1
    f["dtmr"] = PCT * (f.tar_fmr01.to_numpy() - base.loc[key, "tar_fmr01"].to_numpy())
    f["ratio"] = f.n_fit / f.dim
    near = (f.ratio >= NEAR_D[0]) & (f.ratio < NEAR_D[1])
    M.add("fsneardlo", NEAR_D[0], "{:.1f}")
    M.add("fsneardhi", NEAR_D[1], "{:.1f}")
    for nm, sel, up in (("neard", near, False), ("offd", ~near, True), ("fard", f.ratio >= 2, True)):
        g = f[sel]
        M.add(f"fs{nm}n", int(len(g)), "{:d}")          # partial fits (encoder x split x fit) in the band
        if g.empty:
            M.set(f"fs{nm}relmax", "--")
            M.set(f"fs{nm}tmrdropmax", "--")
            continue
        M.add(f"fs{nm}relmax", 100 * g.rel.max(), "{:.0f}")
        if up:                                   # quoted as "at most": rounded up
            M.up(f"fs{nm}tmrdropmax", -g.dtmr.min(), 1)
        else:
            M.add(f"fs{nm}tmrdropmax", -g.dtmr.min(), "{:.0f}")
    for e in ("ctrlvit", "deepprint", "fingervit", "vitb"):
        if e in set(f.enc):
            M.add(f"fsdim{e}", int(f[f.enc == e].dim.iloc[0]), "{:,d}")
    # ctrl-vit (d = 768): the 10% fits (n close to d)
    c = f[(f.enc == "ctrlvit") & (f.fit == "def10")]
    if len(c):
        M.add("fstenthtmrctrlvitmin", PCT * c.tar_fmr01.min())
        M.add("fstenthrankonectrlvitmin", PCT * c.rank1.min())
        M.add("fstenthworstnctrlvit", int(c.loc[c.eer.idxmax(), "n_fit"]), "{:d}")
    # DeepPrint (d = 512): the subsets of the balanced subset's size are close to d, the 10% fits are not
    dpn = f[(f.enc == "deepprint") & f.fit.isin(["defrand", "defsub"])]
    if len(dpn):
        M.add("fssmalleerdeepprintmax", PCT * dpn.eer.max())
        M.add("fssmalltmrdeepprintmin", PCT * dpn.tar_fmr01.min())
        M.add("fssmallworstndeepprint", int(dpn.loc[dpn.eer.idxmax(), "n_fit"]), "{:d}")
        dp0 = base.loc["deepprint"]
        M.add("fsfulleerdeepprintmin", PCT * dp0.eer.min())
        M.add("fsfulleerdeepprintmax", PCT * dp0.eer.max())
        M.add("fsfulltmrdeepprintmin", PCT * dp0.tar_fmr01.min())
        d10 = f[(f.enc == "deepprint") & (f.fit == "def10")]
        M.add("fstentheerdeepprintmax", PCT * d10.eer.max())
    fv = f[(f.enc == "fingervit") & (f.fit == "def25")]
    if len(fv):
        M.add("fsquartereerfingervitmax", PCT * fv.eer.max())
        M.add("fsfulleerfingervitmax", PCT * base.loc["fingervit"].eer.max())


def person_overlap(M, part_csv: Path, train_csv: Path) -> None:
    """Persons shared by the corpus and ctrl-vit's training data, and subject keys that span two partition units.

    The subject key is the finger label without its finger code. It identifies a person only in SUBJECT_SOURCES; in
    FVC it names a database and in PolyU it is empty, so those keys are left out. Macros \\Rovpersons{,shared}: persons
    of the six sources and those with other fingers among ctrl-vit's training or validation fingers; \\Rxlink...:
    persons whose subject key the compilation also uses in another source (two partition units), and the number of
    (person, split) combinations in which their units fall into different sets.
    """
    p, t = pd.read_csv(part_csv), pd.read_csv(train_csv)
    if (p.groupby("finger").unit.nunique() > 1).any():
        raise SystemExit("a finger spans two partition units")
    if set(p.finger) & set(t.identity) or set(p.path) & set(t.path):
        raise SystemExit("ctrl-vit's training list shares a finger or an image with the corpus")
    p["subj"] = p.finger.str.rsplit(":", n=1).str[0]
    q = p[p.source.isin(SUBJECT_SOURCES)]
    persons = set(q.subj)
    shared = persons & set(t.identity.str.rsplit(":", n=1).str[0])
    M.add("ovpersons", len(persons), "{:,d}")
    M.add("ovpersonsshared", len(shared), "{:,d}")
    nu = q.groupby("subj").unit.nunique()
    multi = list(nu[nu > 1].index)
    splits = [c for c in p.columns if c.startswith("split")]
    apart = sum(int(q[q.subj == k].groupby("unit")[c].first().nunique() > 1) for k in multi for c in splits)
    M.add("xlinkpersons", len(multi), "{:d}")
    M.set("xlinkpersonsword", NUMWORD[len(multi)])
    M.add("xlinkapart", apart, "{:d}")
    M.add("xlinkcombos", len(multi) * len(splits), "{:d}")


def _poly(keys) -> str:
    hit = [k for k in keys if "poly" in str(k).lower()]
    return hit[0] if hit else ""


def dupsens(M, d: pd.DataFrame, sup: Path) -> None:
    sp = d[d.kind == "ds_split"].drop_duplicates("seed").set_index("seed")
    for col, nm in (("n_tgt_dropped", "tgtdrop"), ("n_atk_dropped", "atkdrop"), ("n_cross_atk_tgt", "cross")):
        M.add(f"ds{nm}min", int(sp[col].min()), "{:d}")
        M.add(f"ds{nm}max", int(sp[col].max()), "{:d}")
    for side in ("tgt", "atk"):                      # dropped images pooled over the five splits, by source
        pooled: dict = {}
        for dct in sp[f"{side}_dropped_by_source"]:
            for k, v in (dct or {}).items():
                pooled[k] = pooled.get(k, 0) + v
        tot = sum(pooled.values())
        pk = _poly(pooled)
        M.add(f"ds{side}droptotal", int(tot), "{:d}")
        M.add(f"ds{side}droppolyu", int(pooled.get(pk, 0)), "{:d}")
        M.add(f"ds{side}droppolyushare", 100 * pooled.get(pk, 0) / tot if tot else 0.0, "{:.1f}")
    pr = d[d.kind == "ds_probe"]
    encs = [e for e in ENC_ORDER if e in set(pr.enc)]
    g = {p: pr.groupby(["enc", "cfg", "attr", "variant"])[p].mean() * PCT for p in ("lin", "knn")}
    ch_src, ch_all = [], []
    for e in encs:
        for cfg in ("raw", "rp256"):
            for a in ATTRS:
                for p in ("lin", "knn"):
                    c = g[p][(e, cfg, a, "excl_both")] - g[p][(e, cfg, a, "none")]
                    ch_all.append(c)
                    if a == "src":
                        ch_src.append(c)
    M.set("dssrcmean", signed(float(np.mean(ch_src)), 1))
    M.up("dssrcmaxabs", float(np.max(np.abs(ch_src))), 1)
    M.up("dsallmaxabs", float(np.max(np.abs(ch_all))), 1)
    src = pr[(pr.attr == "src")]
    rec = {}
    for _, r in src.iterrows():
        rk = r.rec_knn if isinstance(r.rec_knn, dict) else {}
        key = _poly(rk)
        if key:
            rec.setdefault((r.enc, r.cfg, r.variant), []).append(PCT * rk[key])
    rmean = {k: float(np.mean(v)) for k, v in rec.items()}
    rch = [rmean[(e, cfg, "excl_both")] - rmean[(e, cfg, "none")] for e in encs for cfg in ("raw", "rp256")
           if (e, cfg, "none") in rmean and (e, cfg, "excl_both") in rmean]
    if rch:
        M.set("dspolyurecmean", signed(float(np.mean(rch)), 1))
        M.up("dspolyurecmaxabs", float(np.max(np.abs(rch))), 1)
    rows = []
    for e in encs:
        cells = []
        for p in ("lin", "knn"):
            cells += [f"{g[p][(e, 'raw', 'src', 'none')]:.1f}", f"{g[p][(e, 'raw', 'src', 'excl_both')]:.1f}"]
        for v in ("none", "excl_both"):
            cells.append(f"{rmean.get((e, 'raw', v), float('nan')):.1f}")
        rows.append(f"{ENC_NAME[e]} & " + " & ".join(cells) + " \\\\")
    (sup / "tab_s_dupsens_rows.tex").write_text("\n".join(rows) + "\n")


def dinov2b(M, grid: pd.DataFrame, mlpg: pd.DataFrame, ref_grid: pd.DataFrame, ref_mlpg: pd.DataFrame,
            summary: dict, sup: Path) -> None:
    both = _ref(pd.concat([grid, ref_grid[ref_grid.enc == "ctrlvit"]], ignore_index=True),
                pd.concat([mlpg, ref_mlpg[ref_mlpg.enc == "ctrlvit"]], ignore_index=True)
                if not mlpg.empty else pd.DataFrame())
    m = both.groupby(["enc", "erasure", "cfg", "attr", "probe"]).ba.mean()
    diffs = []
    for a in ATTRS:
        best = {e: round(max(m[(e, "none", "raw", a, p)] for p in PROBES if (e, "none", "raw", a, p) in m.index), 1)
                for e in ("dinov2b", "ctrlvit")}                 # rounded as printed, so that the differences add up
        M.add(f"dino{a}best", best["dinov2b"])
        M.set(f"dino{a}bestdiff", signed(best["dinov2b"] - best["ctrlvit"], 1))
        diffs.append(best["dinov2b"] - best["ctrlvit"])
        for cfg in ("raw", "rp256"):
            M.add(f"dino{word(cfg)}{a}knn", m[("dinov2b", "none", cfg, a, "knn")])
    M.set("dinobestdiffmean", signed(float(np.mean(diffs)), 1))
    u = grid[grid.kind == "utility"]
    for cfg in ("raw", "rp256"):
        M.add(f"dino{word(cfg)}eer", PCT * float(u[(u.erasure == "none") & (u.cfg == cfg)].eer.mean()), "{:.2f}")
    chk = summary.get("ctrl_recipe_check", {})
    if chk:
        M.set("dinoctrlcheckmincos", f"{np.floor(chk['min_cosine'] * 1e6) / 1e6:.6f}")   # a minimum: rounded down
        M.add("dinoctrlcheckrows", int(chk["rows"]), "{:,d}")
    # paired comparison in the format of Table 12 (cells: attribute x state x linear/k-NN probe, split means)
    gl = _grid_long(pd.concat([grid, ref_grid[ref_grid.enc == "ctrlvit"]], ignore_index=True))
    cmp_ = compare(gl[gl.enc == "ctrlvit"].assign(enc="ctrl"), gl[gl.enc == "dinov2b"].assign(enc="ctrl"))
    M.add("ablidentcells", len(cmp_), "{:d}")
    M.set("ablidentmean", signed(float(cmp_.change.mean()), 1))
    M.add("ablidentmeanabs", abs(float(cmp_.change.mean())), "{:.1f}")
    M.up("ablidentmaxabs", float(cmp_.change.abs().max()), 1)
    M.add("ablidentflips", int((cmp_.above_ref != cmp_.above_alt).sum()), "{:d}")
    M.set("ablidentmin", signed(float(cmp_.change.min()), 1))
    M.add("ablidentpositive", int((cmp_.change > 0).sum()), "{:d}")
    cmp_.to_csv(sup / "ablation_identity_cells.csv", index=False, float_format="%.4f")


def aggregate(M, out, r2=None, grid=None, mlp_grouped=None) -> None:
    code = Path(__file__).resolve().parents[1]
    person_overlap(M, code / "splits" / "partitions.csv", code / "ctrlvit_train" / "train_list.csv")
    if not r2 or not Path(r2).is_dir():
        return
    r2 = Path(r2)
    sup = Path(out) / "generated" / "supplement"
    sup.mkdir(parents=True, exist_ok=True)
    ref_grid, ref_mlpg = _load(grid), _load(mlp_grouped)
    ref = _ref(ref_grid, ref_mlpg)
    fs = _load(r2 / "fitsize")
    if not fs.empty:
        fitsize(M, fs, ref, ref_grid[ref_grid.kind == "utility"], sup)
    ds = _load(r2 / "dupsens")
    if not ds.empty:
        dupsens(M, ds, sup)
    g = _load(r2 / "grid")
    if not g.empty:
        sj = r2 / "dinov2b_summary.json"
        dinov2b(M, g, _load(r2 / "mlpg"), ref_grid, ref_mlpg, json.loads(sj.read_text()) if sj.exists() else {}, sup)
