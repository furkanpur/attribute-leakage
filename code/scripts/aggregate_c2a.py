"""Aggregate run_imbalance_hyper.py (class imbalance R3-8, tuned probes R3-17, CPU cost R3-19) into number macros
(prefix \\Rxa...), supplement CSVs and LaTeX row files. Runs locally on the aggregate JSON lines.

Usage: python scripts/aggregate_c2a.py --results ../results/c2a_v5 --out ../manuscript
       (or call aggregate(results_dir, out, M) from another aggregator with its Macros instance)

Conventions (as aggregate_revision.py): balanced accuracies are in points; a table cell is the mean over splits of
the mean over encoders, with the standard deviation of that per-split mean over splits. A "cell" in a macro range
is one encoder x attribute (x state) combination averaged over its splits. A probe is "above chance" in a cell when
the lower end of the 95% t-interval over splits exceeds the chance level 1/K.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import math

from scripts.aggregate import ATTR, ATTR_NAME, CHANCE, ENC, ENC_NAME, ENC_ORDER, Macros, fmt_msd, signed

PCT = 100.0
STATES = (("none", "raw"), ("none", "rp256"), ("leace", "rp256"), ("leace_db", "rp256"))
STATE_KEY = {("none", "raw"): "raw", ("none", "rp256"): "rp", ("leace", "rp256"): "leace",
             ("leace_db", "rp256"): "leacedb"}
STATE_NAME = {("none", "raw"): "Raw", ("none", "rp256"): "RP-256", ("leace", "rp256"): "LEACE (DEF) + RP-256",
              ("leace_db", "rp256"): "LEACE (DB) + RP-256"}
PROBE_NAME = {"lin": "Linear", "knn": "$k$-NN", "mlp": "MLP"}
PROBE_ORDER = ("lin", "mlp", "knn")          # row order of the probes in every table, as in the article
OPS = (("leace_fit", "LEACE fit (DEF)"), ("leace_apply", "LEACE apply (all images)"),
       ("inlp_iteration", "INLP, one iteration (DEF)"), ("rp256_transform", "RP-256 transform (all images)"),
       ("bh512_transform", "BH-512 transform (all images)"), ("linear_fit", "Linear probe fit (ATK)"),
       ("linear_predict", "Linear probe predict (TGT)"), ("mlp_fit", "MLP probe fit (ATK)"),
       ("mlp_predict", "MLP probe predict (TGT)"), ("knn_predict", "$k$-NN probe predict (TGT)"),
       ("kmeans", "$k$-means, four restarts (TGT)"), ("hnsw_build_rp256", "HNSW build, RP-256 (gallery)"),
       ("hnsw_query_rp256", "HNSW search, RP-256 (all queries)"), ("hnsw_build_bh512", "HNSW build, BH-512 (gallery)"),
       ("hnsw_query_bh512", "HNSW search, BH-512 (all queries)"))
OP_KEY = {op: "".join(ch for ch in op if ch.isalpha() and ch != "_") for op, _ in OPS}
OP_KEY.update({"inlp_iteration": "inlpiter", "rp256_transform": "rptransform", "bh512_transform": "bhtransform",
               "hnsw_build_rp256": "hnswbuildrp", "hnsw_query_rp256": "hnswqueryrp",
               "hnsw_build_bh512": "hnswbuildbh", "hnsw_query_bh512": "hnswquerybh"})


def load(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for line in open(f)]
    return pd.DataFrame(rows)


def above(x, chance: float) -> bool:
    """Lower end of the 95% t-interval over splits above chance (False with fewer than two splits)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return False
    return bool(x.mean() - stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) > chance)


def msd(m: float, s: float) -> str:
    if not np.isfinite(m):
        return "--"
    return fmt_msd(m, s) if np.isfinite(s) else f"{m:.1f}"


def msd_signed(m: float, s: float) -> str:
    """A difference: signed mean (no minus on zero) with the SD over splits."""
    if not np.isfinite(m):
        return "--"
    return f"{signed(m, 1)}\\,{{\\scriptsize$\\pm${s:.1f}}}" if np.isfinite(s) else signed(m, 1)


def ms_cell(df: pd.DataFrame, col: str, **sel) -> tuple[float, float]:
    """Mean over splits of the encoder mean, and the SD over splits of that per-split mean."""
    m = np.ones(len(df), bool)
    for k, v in sel.items():
        m &= (df[k] == v).to_numpy()
    d = df[m]
    if d.empty or col not in d:
        return float("nan"), float("nan")
    if d.groupby("seed").enc.nunique().nunique() > 1:
        raise SystemExit(f"aggregate_c2a: splits cover different encoders ({col}, {sel})")
    per = d.groupby("seed")[col].mean()
    return float(per.mean()), float(per.std(ddof=1)) if len(per) > 1 else float("nan")


def ms_time(v: float) -> str:
    """Milliseconds with about three significant digits."""
    if v >= 100:
        return f"{v:,.0f}".replace(",", "{,}")
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def signed_up(v: float, nd: int = 1) -> str:
    """A signed maximum rounded up (towards +inf) to nd decimals, printed with a typographic minus."""
    f = 10 ** nd
    return signed(math.ceil(round(v * f, 9)) / f, nd)


def _range_macros(M: Macros, name: str, cells: pd.Series) -> None:
    """Mean (signed) and largest absolute value (rounded up) of per-cell differences in points."""
    cells = cells.dropna()
    if cells.empty:
        M.set(f"{name}mean", "--")
        M.set(f"{name}maxabs", "--")
        return
    M.set(f"{name}mean", signed(float(cells.mean()), 1))
    M.up(f"{name}maxabs", float(cells.abs().max()), 1)


def _cells(df: pd.DataFrame, col: str, keys=("enc", "erasure", "cfg", "attr")) -> pd.Series:
    """Per-cell mean over splits."""
    return df.groupby(list(keys))[col].mean()


def aggregate(results_dir: Path, out: Path, M: Macros, strict: bool = True, inlp_extra: Path | None = None) -> dict:
    """Write CSVs, row files and macros for whatever part of the results exists; returns a completeness summary.
    inlp_extra: records of scripts/r2_extra.py --what inlpbal (the balanced-subset INLP block on the splits that
    run_imbalance_hyper.py did not cover), added to the INLP records of the imbalance analysis."""
    r = load(Path(results_dir))
    sup = Path(out) / "generated" / "supplement"
    sup.mkdir(parents=True, exist_ok=True)
    gen = Path(out) / "generated"
    done = {}
    if r.empty:
        print("aggregate_c2a: no records", file=sys.stderr)
        return done
    comp = r.groupby(["what", "enc", "seed"]).size().reset_index(name="records")
    comp.to_csv(sup / "c2a_completeness.csv", index=False)
    want = {"imbalance": list(range(5)), "hyper": list(range(5)), "timing": [0]}
    for what, g in comp.groupby("what"):
        if strict and what in want and (sorted(g.enc.unique()) != sorted(ENC) or
                                        sorted(int(v) for v in g.seed.unique()) != want[what] or
                                        len(g) != len(ENC) * len(want[what])):
            raise SystemExit(f"aggregate_c2a: {what} incomplete ({len(g)} jobs)")
        done[what] = {"encoders": sorted(g.enc.unique()), "splits": sorted(int(s) for s in g.seed.unique()),
                      "jobs": int(len(g))}
    if "imbalance" in done:
        if inlp_extra is not None and Path(inlp_extra).is_dir():
            x = load(Path(inlp_extra))
            x = x[x.kind == "imb_inlp"] if not x.empty else x
            if not x.empty:
                have = r[r.kind == "imb_inlp"]
                both = set(zip(have.enc, have.seed)) & set(zip(x.enc, x.seed))
                if both:
                    raise SystemExit(f"aggregate_c2a: INLP records of both runs for {sorted(both)}")
                r = pd.concat([r, x.assign(what="imbalance")], ignore_index=True)
                il = r[r.kind == "imb_inlp"]
                cover = il.groupby("enc").seed.apply(lambda v: sorted(set(int(s) for s in v)))
                if strict and (sorted(cover.index) != sorted(ENC) or any(v != list(range(5)) for v in cover)):
                    raise SystemExit(f"aggregate_c2a: balanced INLP does not cover five splits: {cover.to_dict()}")
                M.add("xainlpsubsplits", int(il.seed.nunique()), "{:d}")
        _imbalance(r, sup, gen, M)
    if "hyper" in done:
        _hyper(r, sup, gen, M)
    if "timing" in done:
        _timing(r, sup, gen, M)
    return done


# ----------------------------------------------------------------------------------------------------------------------
# class imbalance
# ----------------------------------------------------------------------------------------------------------------------
def _imbalance(r: pd.DataFrame, sup: Path, gen: Path, M: Macros) -> None:
    keys = ["enc", "seed", "erasure", "cfg", "attr"]
    w = r[r.kind == "imb_weight"].dropna(axis=1, how="all").copy()
    s = r[r.kind == "imb_sub"].dropna(axis=1, how="all").copy()
    for col in ("lin_bal", "lin_unbal", "knn_prior", "knn_noprior", "mlp_bal", "mlp_unbal"):
        w[col] = PCT * w[col]
    for col in ("lin", "knn", "mlp"):
        s[f"sub_{col}"] = PCT * s[col]
    for col in ("lin", "knn", "mlp"):
        s[f"rnd_{col}"] = PCT * s[f"rand_{col}"] if f"rand_{col}" in s else np.nan
    if "n_rand" not in s:
        s["n_rand"] = np.nan
    ws = w.merge(s[keys + ["sub_lin", "sub_knn", "sub_mlp", "rnd_lin", "rnd_knn", "rnd_mlp", "balance_mode", "n_sub",
                           "n_rand", "min_class", "max_class"]], on=keys, how="left")
    ws["d_lin_unweighted"] = ws.lin_unbal - ws.lin_bal
    ws["d_knn_noprior"] = ws.knn_noprior - ws.knn_prior
    ws["d_mlp_nooversampling"] = ws.mlp_unbal - ws.mlp_bal
    ws["d_lin_sub"] = ws.sub_lin - ws.lin_bal
    ws["d_knn_sub"] = ws.sub_knn - ws.knn_prior
    ws["d_mlp_sub"] = ws.sub_mlp - ws.mlp_bal
    for nm, dflt in (("lin", "lin_bal"), ("knn", "knn_prior"), ("mlp", "mlp_bal")):
        ws[f"d_{nm}_rand"] = ws[f"rnd_{nm}"] - ws[dflt]          # size control: random subset of the same size
        ws[f"d_{nm}_balvsrand"] = ws[f"sub_{nm}"] - ws[f"rnd_{nm}"]  # balancing at equal size
    ws.sort_values(keys).to_csv(sup / "imbalance_summary.csv", index=False, float_format="%.4f")
    # (i) class weighting / prior division / oversampling switched off; (ii) balanced attacker subset
    for nm, col in (("lin", "d_lin_unweighted"), ("knn", "d_knn_noprior"), ("mlp", "d_mlp_nooversampling")):
        _range_macros(M, f"xanoweight{nm}", _cells(ws, col))
    for nm in ("lin", "knn", "mlp"):
        _range_macros(M, f"xabalsub{nm}", _cells(ws, f"d_{nm}_sub"))
        _range_macros(M, f"xarandsub{nm}", _cells(ws, f"d_{nm}_rand"))
        _range_macros(M, f"xabalvsrand{nm}", _cells(ws, f"d_{nm}_balvsrand"))
        for a in ATTR:
            _range_macros(M, f"xabalvsrand{nm}{a}", _cells(ws[ws.attr == a], f"d_{nm}_balvsrand"))
            _range_macros(M, f"xabalsub{nm}{a}", _cells(ws[ws.attr == a], f"d_{nm}_sub"))
    for a in ATTR:
        na = ws[ws.attr == a]
        if na.n_sub.notna().any():
            M.add(f"xabalsub{a}nmin", int(na.n_sub.min()), "{:,d}")
            M.add(f"xabalsub{a}nmax", int(na.n_sub.max()), "{:,d}")
            M.add(f"xaatk{a}nmin", int(na.n_train.min()), "{:,d}")
            M.add(f"xaatk{a}nmax", int(na.n_train.max()), "{:,d}")
            # images per class in the balanced subset (whole units per class for the source, so not all equal)
            M.add(f"xabalsub{a}classmin", int(na.min_class.min()), "{:,d}")
            M.add(f"xabalsub{a}classmax", int(na.max_class.max()), "{:,d}")
    # does the k-NN probe stay above chance after LEACE (DB) + RP-256 when the attacker's rows are class-balanced?
    db = ws[(ws.erasure == "leace_db") & (ws.cfg == "rp256")]
    n_def = n_sub = n_cells = 0
    for (e, a), g in db.groupby(["enc", "attr"]):
        ch = PCT * CHANCE[a]
        n_cells += 1
        n_def += above(g.knn_prior, ch)
        n_sub += above(g.sub_knn, ch)
    M.add("xabalsubknndbcells", n_cells, "{:d}")
    M.add("xabalsubknndbabovedefault", n_def, "{:d}")
    M.add("xabalsubknndbabove", n_sub, "{:d}")
    # share of the chance-normalised k-NN leakage that DB-fitted LEACE leaves on RP-256 templates, for an attacker
    # trained on all attacker rows (default) and on the class-balanced subset; reference: unerased RP-256 templates
    # with the same attacker rows (mean balanced accuracy over splits first)
    def _l(ba, a):
        c = PCT * CHANCE[a]
        return (ba - c) / (PCT - c)
    mk = ws.groupby(["enc", "erasure", "cfg", "attr"])[["knn_prior", "sub_knn"]].mean()
    for col, nm in (("knn_prior", "def"), ("sub_knn", "bal")):
        if mk[col].isna().any():
            continue
        keep = {(e, a): 100 * _l(mk.loc[(e, "leace_db", "rp256", a), col], a)
                / _l(mk.loc[(e, "none", "rp256", a), col], a) for e in ENC if (e, "none", "rp256", ATTR[0]) in mk.index
                for a in ATTR}
        encs = sorted({e for e, _ in keep})
        for a in ATTR:
            M.add(f"xaknnkeep{nm}{a}mean", float(np.mean([keep[(e, a)] for e in encs])), "{:.0f}")
            if "ctrlvit" in encs:
                M.add(f"xaknnkeep{nm}{a}ctrlvit", keep[("ctrlvit", a)], "{:.0f}")
        if "ctrlvit" in encs:
            M.add(f"xaknnkeep{nm}ctrlvitmin", min(keep[("ctrlvit", a)] for a in ATTR), "{:.0f}")
            M.add(f"xaknnkeep{nm}ctrlvitmax", max(keep[("ctrlvit", a)] for a in ATTR), "{:.0f}")
        M.add(f"xaknnkeep{nm}mean", float(np.mean(list(keep.values()))), "{:.0f}")

    # (iii) LEACE fitted on a source-balanced DEF subset / with equal source weights, versus the standard DEF fit
    d = r[r.kind == "imb_defbal"].dropna(axis=1, how="all").copy()
    f = r[r.kind == "imb_deffit"].dropna(axis=1, how="all").copy()
    base = w[(w.erasure == "leace") & (w.cfg == "rp256")][["enc", "seed", "attr", "lin_bal", "knn_prior", "mlp_bal"]]
    if not d.empty:
        for col in ("lin", "knn", "mlp"):
            d[col] = PCT * d[col]
        dm = d.merge(base, on=["enc", "seed", "attr"], how="left")
        dm["d_lin"] = dm.lin - dm.lin_bal
        dm["d_knn"] = dm.knn - dm.knn_prior
        dm["d_mlp"] = dm.mlp - dm.mlp_bal
        fcols = ["enc", "seed", "erasure", "rank", "n_fit", "fit_min_source", "fit_max_source", "cov_after_fit"]
        dm = dm.merge(f[fcols], on=["enc", "seed", "erasure"], how="left")
        dm.sort_values(["enc", "seed", "erasure", "attr"]).to_csv(sup / "imbalance_def_fit.csv", index=False,
                                                                  float_format="%.6g")
        for era, nm in (("leace_defsub", "defsub"), ("leace_defw", "defw")):
            de = dm[dm.erasure == era]
            for p in ("lin", "knn", "mlp"):
                _range_macros(M, f"xa{nm}{p}", de.groupby(["enc", "attr"])[f"d_{p}"].mean())
        if not f.empty:
            M.add("xadefsubnfitmin", int(f[f.erasure == "leace_defsub"].n_fit.min()), "{:d}")
            M.add("xadefsubnfitmax", int(f[f.erasure == "leace_defsub"].n_fit.max()), "{:d}")
        # row file: standard DEF fit versus the two balanced fits
        lines = []
        for i, a in enumerate(ATTR):
            for k, p in enumerate(PROBE_ORDER):
                cells = [f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})" if k == 0 else "", PROBE_NAME[p]]
                cells.append(msd(*ms_cell(dm[dm.erasure == "leace_defsub"], {"lin": "lin_bal", "knn": "knn_prior",
                                                                              "mlp": "mlp_bal"}[p], attr=a)))
                for era in ("leace_defsub", "leace_defw"):
                    cells.append(msd(*ms_cell(dm, p, erasure=era, attr=a)))
                lines.append(" & ".join(cells) + r" \\")
            if i < len(ATTR) - 1:
                lines.append(r"\addlinespace")
        (gen / "tab_s_imbalance_def_rows.tex").write_text("\n".join(lines) + "\n")

    # row file: default, without weighting/prior/oversampling, and on a class-balanced attacker subset
    lines = []
    for i, a in enumerate(ATTR):
        for k, (p, c0, c1) in enumerate((("lin", "lin_bal", "lin_unbal"), ("mlp", "mlp_bal", "mlp_unbal"),
                                         ("knn", "knn_prior", "knn_noprior"))):
            cells = [f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})" if k == 0 else "", PROBE_NAME[p]]
            for era, cfg in (("none", "raw"), ("leace_db", "rp256")):
                for col in (c0, c1, f"sub_{p}"):
                    cells.append(msd(*ms_cell(ws, col, erasure=era, cfg=cfg, attr=a)))
            lines.append(" & ".join(cells) + r" \\")
        if i < len(ATTR) - 1:
            lines.append(r"\addlinespace")
    (gen / "tab_s_imbalance_rows.tex").write_text("\n".join(lines) + "\n")

    # (iv) residual per-class recall versus class size (source and device code: 9 and 10 classes; Spearman over
    # classes per encoder x split x state x attribute x probe, then averaged over splits)
    rc = r[r.kind == "imb_recall"].dropna(axis=1, how="all").copy()
    if not rc.empty:
        rc.sort_values(["enc", "seed", "erasure", "attr", "cls"]).to_csv(sup / "class_recall.csv", index=False,
                                                                          float_format="%.4f")
        rho = []
        for (e, sd, era, a), g in rc[rc.attr.isin(["src", "dev"])].groupby(["enc", "seed", "erasure", "attr"]):
            for p in ("lin", "knn"):
                v = g[f"rec_{p}"].to_numpy(float)
                n = g.n_atk.to_numpy(float)
                ok = np.std(v) > 0 and np.std(n) > 0 and len(v) >= 4
                rho.append({"enc": e, "seed": sd, "erasure": era, "attr": a, "probe": p, "n_classes": len(v),
                            "rho_atk": float(stats.spearmanr(n, v)[0]) if ok else np.nan,
                            "rho_tgt": float(stats.spearmanr(g.n_tgt.to_numpy(float), v)[0]) if ok else np.nan})
        rho = pd.DataFrame(rho)
        rho.to_csv(sup / "class_recall_spearman.csv", index=False, float_format="%.4f")
        er = rho[rho.erasure.isin(["leace", "leace_db"])]
        cell = er.groupby(["enc", "erasure", "attr", "probe"]).rho_atk.mean().dropna()
        if cell.empty:
            for nm in ("min", "max", "mean"):
                M.set(f"xarecallrho{nm}", "--")
        else:
            M.set("xarecallrhomin", signed(float(cell.min()), 2))
            M.set("xarecallrhomax", signed(float(cell.max()), 2))
            M.set("xarecallrhomean", signed(float(cell.mean()), 2))
            # by attribute and probe (mean over encoders and the two fits), with the range over encoders and fits
            for (a, p), cc in cell.groupby(level=["attr", "probe"]):
                M.set(f"xarecallrho{a}{p}mean", signed(float(cc.mean()), 2))
                M.set(f"xarecallrho{a}{p}min", signed(float(cc.min()), 2))
                M.set(f"xarecallrho{a}{p}max", signed(float(cc.max()), 2))

    # INLP for the source on raw embeddings: balanced DEF subset versus full DEF
    il = r[r.kind == "imb_inlp"].dropna(axis=1, how="all").copy()
    if not il.empty:
        for col in ("lin", "knn"):
            il[col] = PCT * il[col]
        il.sort_values(["enc", "seed", "iters", "fit"]).to_csv(sup / "inlp_balanced.csv", index=False,
                                                                float_format="%.4f")
        pv = il.pivot_table(index=["enc", "seed", "iters"], columns="fit", values=["lin", "knn"])
        for ts, tn in ((8, "eight"), (32, "thirtytwo")):
            if ts not in pv.index.get_level_values("iters"):
                continue
            sub = pv.xs(ts, level="iters")
            for p in ("lin", "knn"):
                diff = (sub[(p, "def_sub")] - sub[(p, "def")]).groupby(level="enc").mean()
                _range_macros(M, f"xainlpsub{tn}{p}", diff)


# ----------------------------------------------------------------------------------------------------------------------
# hyperparameters selected by grouped cross-validation on the attacker's rows
# ----------------------------------------------------------------------------------------------------------------------
def _mlp_selection(mode: str) -> str:
    """'256/0.01' -> '256\\,/\\,$10^{-2}$': the penalty as a power of ten, the notation of the grid in the text."""
    width, pen = mode.split("/")
    x = float(pen)
    e = round(math.log10(x)) if x > 0 else 0
    pen_txt = f"$10^{{{e}}}$" if x > 0 and math.isclose(x, 10.0 ** e) else pen
    return f"{width}\\,/\\,{pen_txt}"


def _hyper(r: pd.DataFrame, sup: Path, gen: Path, M: Macros) -> None:
    h = r[r.kind == "hyp"].dropna(axis=1, how="all").copy()
    h["ba_default"] = PCT * h.ba_default
    h["ba_tuned"] = PCT * h.ba_tuned
    h["diff"] = h.ba_tuned - h.ba_default
    h["selected"] = h.selected.astype(str)
    h["cv"] = h.cv.map(json.dumps)
    h.sort_values(["enc", "seed", "erasure", "cfg", "attr", "probe"]).to_csv(sup / "hyper_selected.csv", index=False,
                                                                             float_format="%.4f")
    cells = h.groupby(["enc", "erasure", "cfg", "attr", "probe"]).agg(
        default=("ba_default", list), tuned=("ba_tuned", list), diff=("diff", "mean")).reset_index()
    M.set("xahypmeandiff", signed(float(h["diff"].mean()), 1))
    M.set("xahypmaxdiff", signed_up(float(cells["diff"].max())))
    M.set("xahypmaxdiffsingle", signed_up(float(h["diff"].max())))
    M.set("xahypmindiff", signed(float(cells["diff"].min()), 1))
    rows = []
    for st in STATES:
        for p in PROBE_ORDER:
            sel = h[(h.erasure == st[0]) & (h.cfg == st[1]) & (h.probe == p)]
            nm = f"xahyp{p}{STATE_KEY[st]}"
            if sel.empty:
                continue
            c = cells[(cells.erasure == st[0]) & (cells.cfg == st[1]) & (cells.probe == p)]["diff"]
            M.set(f"{nm}meandiff", signed(float(sel["diff"].mean()), 1))
            M.set(f"{nm}maxdiff", signed_up(float(c.max())))
            mode = sel.selected.value_counts()
            rows.append((st, p, *ms_cell(sel, "diff"), float(c.min()), float(c.max()), mode.index[0],
                         PCT * mode.iloc[0] / len(sel), len(sel)))
    # does tuning change a conclusion? above-chance status per encoder x attribute (x state x probe) cell
    flips = 0
    for _, c in cells.iterrows():
        ch = PCT * CHANCE[c.attr]
        flips += above(c.default, ch) != above(c.tuned, ch)
    M.add("xahypcells", len(cells), "{:d}")
    M.add("xahypflips", flips, "{:d}")
    for p, nm in (("knn", "knn"), ("lin", "lin"), ("mlp", "mlp")):
        db = cells[(cells.erasure == "leace_db") & (cells.probe == p)]
        if db.empty:
            continue
        M.add(f"xahyp{nm}dbcells", len(db), "{:d}")
        M.add(f"xahyp{nm}dbabovedefault", sum(above(c.default, PCT * CHANCE[c.attr]) for _, c in db.iterrows()),
              "{:d}")
        M.add(f"xahyp{nm}dbabovetuned", sum(above(c.tuned, PCT * CHANCE[c.attr]) for _, c in db.iterrows()), "{:d}")
    # the selected k and C are reported so that a reader sees whether the default sits inside the selected range
    for p in ("lin", "knn"):
        s = h[h.probe == p].selected.astype(float)
        if not s.empty:
            M.set(f"xahyp{p}selmin", f"{s.min():g}")
            M.set(f"xahyp{p}selmax", f"{s.max():g}")
    lines = []
    prev = None
    for st, p, m, s, lo, hi, mode, share, n in rows:
        if prev is not None and st != prev:
            lines.append(r"\addlinespace")
        sel_txt = (_mlp_selection(mode) if p == "mlp" else
                   f"${'C' if p == 'lin' else 'k'}={float(mode):g}$")
        lines.append(" & ".join([STATE_NAME[st] if st != prev else "", PROBE_NAME[p], msd_signed(m, s),
                                 f"[{signed(lo, 1)}, {signed(hi, 1)}]", f"{sel_txt} ({share:.0f}\\%)"]) + r" \\")
        prev = st
    (gen / "tab_s_hyper_rows.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
# CPU cost (single thread, median of repeats)
# ----------------------------------------------------------------------------------------------------------------------
def _timing(r: pd.DataFrame, sup: Path, gen: Path, M: Macros) -> None:
    t = r[r.kind == "timing"].dropna(axis=1, how="all").copy()
    meta = r[r.kind == "timing_meta"].dropna(axis=1, how="all").copy()
    t["ms_median"] = 1e3 * t.seconds_median
    t["seconds_all"] = t.seconds_all.map(json.dumps)
    t.sort_values(["enc", "op"]).to_csv(sup / "cost_cpu.csv", index=False, float_format="%.6g")
    if not meta.empty:
        meta.sort_values("enc").to_csv(sup / "cost_cpu_meta.csv", index=False, float_format="%.6g")
    encs = [e for e in ENC_ORDER if e in set(t.enc)]
    tt = t.groupby(["enc", "op"]).ms_median.median()
    if "ctrlvit" in encs:
        for op, _ in OPS:
            if ("ctrlvit", op) in tt.index:
                M.set(f"xatime{OP_KEY[op]}ctrlvit", ms_time(float(tt[("ctrlvit", op)])))
        q = t[(t.enc == "ctrlvit") & (t.op == "hnsw_query_rp256")]
        if not q.empty:
            M.set("xatimehnswqueryrpperqueryctrlvit", ms_time(float(q.per_query_ms.iloc[0])))
        mm = meta[meta.enc == "ctrlvit"]
        if not mm.empty:
            M.add("xapeakmemctrlvit", float(mm.peak_rss_mb.iloc[0]), "{:,.0f}")
            M.add("xatimenimagesctrlvit", int(mm.n_def.iloc[0] + mm.n_atk.iloc[0] + mm.n_tgt.iloc[0]), "{:,d}")
    lines = []
    for op, lab in OPS:
        cells = [lab]
        for e in encs:
            cells.append(ms_time(float(tt[(e, op)])) if (e, op) in tt.index else "--")
        lines.append(" & ".join(cells) + r" \\")
    if not meta.empty:
        lines.append(r"\addlinespace")
        pk = meta.set_index("enc").peak_rss_mb
        lines.append(" & ".join(["Peak resident memory (MB)"] + [f"{pk[e]:,.0f}".replace(",", "{,}")
                                                                if e in pk.index else "--" for e in encs]) + r" \\")
        dims = t.groupby("enc").dim.first()
        lines.append(" & ".join(["Embedding dimension"] + [f"{int(dims[e]):,d}".replace(",", "{,}") for e in encs])
                     + r" \\")
    (gen / "tab_s_cost_cpu_rows.tex").write_text("\n".join(lines) + "\n")
    (gen / "tab_s_cost_cpu_head.tex").write_text(" & ".join(["Operation"] + [ENC_NAME[e] for e in encs]) + r" \\" +
                                                 "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    M = Macros()
    done = aggregate(Path(args.results), Path(args.out), M)
    (Path(args.out) / "generated" / "numbers_c2a.tex").write_text(M.tex())
    print(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
