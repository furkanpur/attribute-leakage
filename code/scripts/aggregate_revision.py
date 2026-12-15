"""Macros and the fitting-set table from the revision analyses (run_revision.py results).

Called from aggregate.py with --revision <dir>. All values are means over the five splits unless stated otherwise;
balanced accuracies and rates are in percent.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

PCT = 100.0


def MLP_OLD(att) -> str:
    """Column of the original MLP values (the main grid's early-stopping split) when the grouped protocol replaced them."""
    return "mlp_ba_orig" if "mlp_ba_orig" in att.columns else "mlp_ba"


def _w(s: str) -> str:
    """Digits to words, so that macro names built from source names stay unique and alphabetic."""
    names = "zero one two three four five six seven eight nine".split()
    return "".join(names[int(ch)] if ch.isdigit() else ch for ch in s)


def load_rev(path) -> pd.DataFrame:
    rows = [json.loads(ln) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for ln in open(f)]
    return pd.DataFrame(rows)


def _pct(df: pd.DataFrame, prefixes) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c.startswith(tuple(prefixes)) and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = PCT * df[c]
    return df


def revision(M, path, att, uti, out: Path, ENC, ATTR, CHANCE, ENC_NAME, ATTR_NAME, signed) -> None:
    r = load_rev(path)
    jobs = r.groupby(["enc", "seed", "part"]).size()
    if len(jobs) != len(ENC) * 5 * 2:
        raise SystemExit(f"revision results incomplete: {len(jobs)} jobs")
    seeds = sorted(r.seed.unique())

    # ---------------- leakage on all target images, the gallery and the later queries ----------------
    lk = _pct(r[r.kind == "leak"], ("lin_", "linn_", "knn_"))
    lm = lk.groupby(["enc", "erasure", "cfg", "attr"]).mean(numeric_only=True)

    def LM(era, cfg, a, col, enc=None):
        if enc is not None:
            return lm.loc[(enc, era, cfg, a), col]
        return float(np.mean([lm.loc[(e, era, cfg, a), col] for e in ENC]))

    M.up("rvnormdiffmax", (lm.linn_all - lm.lin_all).abs().max(), 1)
    M.up("rvnormdiffmaxgal", (lm.linn_gal - lm.lin_gal).abs().max(), 1)
    # paired per encoder and split: GAL-fitted minus DEF-fitted linear accuracy on the held-out queries (RP-256)
    pq = lk[lk.cfg == "rp256"].set_index(["enc", "seed", "erasure", "attr"])["lin_qry"]
    for a in ("src", "qual"):
        d = np.array([pq.loc[(e, s, "leace_gal", a)] - pq.loc[(e, s, "leace", a)] for e in ENC for s in seeds])
        M.set(f"rvgaldefqry{a}mean", signed(d.mean(), 1))
        M.add(f"rvgaldefqry{a}sd", d.std(ddof=1), "{:.1f}")
        M.add(f"rvgaldefqry{a}neg", int((d < 0).sum()), "{:d}")
        M.add(f"rvgaldefqry{a}n", len(d), "{:d}")
    for era in ("none", "leace", "leace_db", "leace_gal"):
        for cfg in ("raw", "rp256"):
            for a in ATTR:
                for col in ("lin_all", "linn_all", "knn_all", "lin_gal", "knn_gal", "lin_qry", "knn_qry"):
                    M.add(f"rv{era}{cfg.replace('256', 'q')}{a}{col}", LM(era, cfg, a, col))
    # A0 on the gallery (SRC and QUAL; DEV and IMP have one class in the gallery)
    for a in ("src", "qual"):
        M.add(f"rvnmigal{a}max", lm.xs(("none", "rp256", a), level=(1, 2, 3)).nmi_gal.max(), "{:.2f}")
        M.add(f"rvnmiall{a}max", lm.xs(("none", "rp256", a), level=(1, 2, 3)).nmi_all.max(), "{:.2f}")
    # A0 on all target images after each fit (RP-256; this run's own clustering), maximum over the encoders
    for era in ("leace", "leace_gal", "leace_db"):
        for a in ATTR:
            M.add(f"rvnmi{era.replace('_', '')}{a}max", lm.xs((era, "rp256", a), level=(1, 2, 3)).nmi_all.max(),
                  "{:.2f}")

    # gallery composition (one image per target finger in corpus order)
    sup = r[(r.kind == "support")]
    one = sup.drop_duplicates("seed")
    galdev, galimp = set(), set()
    for _, s in one.iterrows():
        galdev |= set(s["dev_gal"]["classes"])
        galimp |= set(s["imp_gal"]["classes"])
    M.set("rvgaldev", ", ".join(sorted(galdev)))
    M.set("rvgalimp", {"roll": "rolled", "plain": "plain", "slap": "slap"}.get(next(iter(galimp)), "")
          if len(galimp) == 1 else ", ".join(sorted(galimp)))
    M.add("rvgaldevn", len(galdev), "{:d}")
    gal_n = [s["src_gal"]["images"] for _, s in one.iterrows()]
    M.add("rvgalmin", min(gal_n), "{:d}")
    M.add("rvgalmax", max(gal_n), "{:d}")
    sd_gal = [s["dev_gal"]["images"] for _, s in one.iterrows()]
    M.add("rvgalsdmin", min(sd_gal), "{:d}")
    M.add("rvgalsdmax", max(sd_gal), "{:d}")
    # label-budget units (all five splits, as the budget experiment from v5 on; v4 used the first three)
    bu = [s["budget_units"] for _, s in one.iterrows()]
    for f, nm in (("0.02", "two"), ("0.05", "five"), ("0.1", "ten"), ("1.0", "all")):
        M.add(f"rvbudunits{nm}", np.mean([b[f] for b in bu]), "{:.0f}")
    sup_dir = out / "generated" / "supplement"
    sup_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"frac": float(f), "split": int(s["seed"]), "units_total_all_sources": int(s["budget_units"][f])}
                  for _, s in one.iterrows() for f in s["budget_units"]]
                 ).sort_values(["frac", "split"]).to_csv(sup_dir / "label_budget_units.csv", index=False)

    # utility of the prospective (gallery-fitted) eraser, paired with the unerased pipeline of the main grid
    ug = r[r.kind == "utility"].copy()
    for col in ("eer", "tar_fmr01", "rank1", "hnsw_rank1"):
        ug[col] = PCT * ug[col]
    ug = ug.set_index(["enc", "seed", "cfg"])
    gu = uti[uti.erasure == "none"].set_index(["enc", "seed", "cfg"])
    for cfg in ("raw", "rp256"):
        for col, nm in (("eer", "eer"), ("tar_fmr01", "tar"), ("hnsw_rank1", "hnswrankone")):
            means = [np.mean([ug.loc[(e, s, cfg), col] - gu.loc[(e, s, cfg), col] for s in seeds]) for e in ENC]
            M.set(f"rvgalfit{cfg.replace('256', 'q')}d{nm}min", signed(min(means)))
            M.set(f"rvgalfit{cfg.replace('256', 'q')}d{nm}max", signed(max(means)))

    # ---------------- equal-size fits: target half A inside the fit, half B outside ----------------
    hl = _pct(r[r.kind == "halves_leak"], ("lin_", "knn_"))
    hm = hl.groupby(["enc", "erasure", "cfg", "attr"]).mean(numeric_only=True)

    def HM(era, cfg, a, col):
        return float(np.mean([hm.loc[(e, era, cfg, a), col] for e in ENC]))

    # ctrl-vit alone (the encoder with a low EER): linear source accuracy on halves A and B, DEF and equal-size fits
    for era in ("leace", "leace_mA"):
        for col in ("lin_a", "lin_b", "knn_a", "knn_b"):
            M.add(f"rvhctrl{era.replace('_', '').lower()}{col.replace('_', '')}", hm.loc[("ctrlvit", era, "rp256", "src"), col])

    for era in ("leace", "leace_mA", "leace_dbA"):
        for cfg in ("raw", "rp256"):
            for a in ATTR:
                for col in ("lin_a", "lin_b", "knn_a", "knn_b"):
                    M.add(f"rvh{era.lower()}{cfg.replace('256', 'q')}{a}{col}", HM(era, cfg, a, col))
    hv = r[r.kind == "halves"]
    M.add("rvhfitsize", np.mean([d["leace"] for d in hv.n_fit]), "{:,.0f}")
    M.add("rvhtga", hv.n_tga.mean(), "{:,.0f}")
    M.add("rvhfingersa", hv.fingers_a.mean(), "{:,.0f}")
    M.add("rvhcovb", hl[hl.erasure == "leace_mA"].cov_b.max(), "{:.3f}")
    M.add("rvhcova", hl[hl.erasure == "leace_mA"].cov_a.max(), "{:.3f}")
    # largest absolute cross-covariance entry: on the fitting set (bound) and on each half (mean over runs)
    for era, nm in (("leace", "def"), ("leace_mA", "eq")):
        for st in ("a", "b"):
            M.add(f"rvhcovmean{nm}{st}", hl[hl.erasure == era][f"cov_{st}"].mean(), "{:.4f}")
    cfit = float(hl[hl.erasure == "leace_mA"].cov_fit.max())
    ex = int(np.floor(np.log10(cfit)))
    M.set("rvhcovfitmax", f"${np.ceil(round(cfit / 10.0 ** (ex - 1), 9)) / 10:.1f}\\times10^{{{ex}}}$")
    # chance-normalised reduction of linear leakage on the halves, relative to the DEF fit (RP-256)
    for st in ("a", "b"):
        red = []
        for e in ENC:
            for a in ATTR:
                c = CHANCE[a] * PCT
                l0 = (hm.loc[(e, "leace", "rp256", a), f"lin_{st}"] - c)
                l1 = (hm.loc[(e, "leace_mA", "rp256", a), f"lin_{st}"] - c)
                red.append(PCT * (1 - l1 / l0) if l0 > 0 else np.nan)
        M.add(f"rvhred{st}", np.nanmean(red), "{:.0f}")

    # ---------------- tables: fitting sets (rows attribute x probe; mean over encoders +- SD over splits) ----------
    # With enc given, the same rows for one encoder (mean +- SD over splits; Supplementary Material).
    def ms(frame, era, cfg, a, col, enc=None):
        sel = frame[(frame.erasure == era) & (frame.cfg == cfg) & (frame.attr == a)]
        if enc is not None:
            sel = sel[sel.enc == enc]
        elif sel.groupby("seed").enc.nunique().min() != len(ENC):
            raise SystemExit(f"incomplete encoder set for {era}/{cfg}/{a}/{col}")
        per_split = sel.groupby("seed")[col].mean()
        return per_split.mean(), per_split.std()

    def msd(m, s):
        return f"{m:.1f}\\,{{\\scriptsize$\\pm${s:.1f}}}"

    probes = (("lin", "Linear"), ("knn", "$k$-NN"))

    def fitset_rows(enc=None):
        lines = []
        for i, a in enumerate(ATTR):
            for k, (p, lab) in enumerate(probes):
                cells = [f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})" if k == 0 else "", lab]
                for era in ("leace", "leace_mA", "leace_dbA"):
                    for st in ("a", "b"):
                        m, s = ms(hl, era, "rp256", a, f"{p}_{st}", enc)
                        ref = HM(era, "rp256", a, f"{p}_{st}") if enc is None else hm.loc[(enc, era, "rp256", a),
                                                                                         f"{p}_{st}"]
                        if abs(m - ref) > 1e-9:
                            raise SystemExit("halves: mean of split means differs from mean of encoder means")
                        cells.append(msd(m, s))
                lines.append(" & ".join(cells) + r" \\")
            if i < len(ATTR) - 1:
                lines.append(r"\addlinespace")
        return "\n".join(lines) + "\n"

    def gallery_rows(enc=None):
        lines = []
        for i, a in enumerate(ATTR):
            for k, (p, lab) in enumerate(probes):
                # the queries hold nine of the ten device codes, so chance lies between 1/10 and 1/9 there
                head = "DEV (10.0--11.1)" if a == "dev" else f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})"
                cells = [head if k == 0 else "", lab]
                for era in ("none", "leace", "leace_gal", "leace_db"):
                    for st in ("gal", "qry"):
                        if a in ("dev", "imp") and st == "gal":
                            cells.append("--")
                            continue
                        m, s = ms(lk, era, "rp256", a, f"{p}_{st}", enc)
                        ref = LM(era, "rp256", a, f"{p}_{st}", enc)
                        if abs(m - ref) > 1e-9:
                            raise SystemExit("gallery: mean of split means differs from mean of encoder means")
                        cells.append(msd(m, s))
                lines.append(" & ".join(cells) + r" \\")
            if i < len(ATTR) - 1:
                lines.append(r"\addlinespace")
        return "\n".join(lines) + "\n"

    (out / "generated" / "tab_fitset_rows.tex").write_text(fitset_rows())
    (out / "generated" / "tab_gallery_rows.tex").write_text(gallery_rows())
    sup_dir = out / "generated" / "supplement"
    sup_dir.mkdir(parents=True, exist_ok=True)
    (sup_dir / "sup_fitset_ctrlvit_rows.tex").write_text(fitset_rows("ctrlvit"))
    (sup_dir / "sup_gallery_ctrlvit_rows.tex").write_text(gallery_rows("ctrlvit"))

    # ---------------- verification by impostor type ----------------
    vf = r[r.kind == "verif"].copy()
    for c in ("eer", "eer_w", "tar_fmr01", "tar_fmr01_w", "tmr_thr", "fmr_w_thr", "fmr_c_thr"):
        vf[c] = PCT * vf[c]
    vm = vf.groupby(["enc", "erasure", "cfg"]).mean(numeric_only=True)
    for e in ENC:
        for era, cfg in (("none", "raw"), ("leace_src", "raw"), ("none", "rp256"), ("leace", "rp256"),
                         ("leace_db", "rp256")):
            nm = f"rvv{e}{era}{cfg.replace('256', 'q')}"
            M.add(nm + "eer", vm.loc[(e, era, cfg), "eer"], "{:.2f}")
            M.add(nm + "eerw", vm.loc[(e, era, cfg), "eer_w"], "{:.2f}")
            M.add(nm + "tarw", vm.loc[(e, era, cfg), "tar_fmr01_w"], "{:.1f}")
    for era, cfg in (("none", "raw"), ("leace_src", "raw"), ("leace_db", "rp256")):
        nm = f"rvv{era}{cfg.replace('256', 'q')}"
        M.add(nm + "fmrwmean", np.mean([vm.loc[(e, era, cfg), "fmr_w_thr"] for e in ENC]), "{:.2f}")
        M.add(nm + "fmrcmean", np.mean([vm.loc[(e, era, cfg), "fmr_c_thr"] for e in ENC]), "{:.3f}")
        d = [vm.loc[(e, era, cfg), "eer_w"] - vm.loc[(e, era, cfg), "eer"] for e in ENC]
        M.set(nm + "eerwdiffmin", signed(min(d)))
        M.set(nm + "eerwdiffmax", signed(max(d)))
    # change of within-source EER under source-only erasure and under DB-fitted joint erasure
    for era, cfg, base in (("leace_src", "raw", "none"), ("leace_db", "rp256", "none")):
        d = [vm.loc[(e, era, cfg), "eer_w"] - vm.loc[(e, base, cfg), "eer_w"] for e in ENC]
        dp = [vm.loc[(e, era, cfg), "eer"] - vm.loc[(e, base, cfg), "eer"] for e in ENC]
        nm = f"rvv{era}{cfg.replace('256', 'q')}"
        M.set(nm + "deerwmin", signed(min(d)))
        M.set(nm + "deerwmax", signed(max(d)))
        M.set(nm + "deermin", signed(min(dp)))
        M.set(nm + "deermax", signed(max(dp)))
    # export: verification columns only, every rate (pooled, within-source and per-source) in per cent;
    # per-source columns are means over the splits in which that source has enough pairs
    psrc_cols = [c for c in vm.columns if (c.startswith("eer_") or c.startswith("tar_fmr01_") or c.startswith("ngen_"))
                 and c not in ("eer_w", "tar_fmr01_w")]
    vx = vm[["eer", "tar_fmr01", "eer_w", "tar_fmr01_w", "thr", "tmr_thr", "fmr_w_thr", "fmr_c_thr",
             "n_gen", "n_imp_w", "n_imp_c"] + psrc_cols].dropna(axis=1, how="all").copy()
    for c in vx.columns:
        if (c.startswith("eer_") or c.startswith("tar_fmr01_")) and c not in ("eer_w", "tar_fmr01_w"):
            vx[c] = PCT * vx[c]
    vx.round(4).to_csv(out / "generated" / "verification_by_source.csv")

    # ---------------- per-source support and recall; six-source analysis ----------------
    srcs = sorted(c[len("lin_rec_"):] for c in lk.columns if c.startswith("lin_rec_"))
    ls = lk[(lk.attr == "src")]
    rec = ls.groupby(["enc", "erasure", "cfg"])[[f"{p}_rec_{s}" for p in ("lin", "knn") for s in srcs]].mean()
    rec.round(1).to_csv(out / "generated" / "source_recall.csv")
    for p in ("lin", "knn"):
        vals = rec.loc[[(e, "none", "raw") for e in ENC], [f"{p}_rec_{s}" for s in srcs]]
        M.add(f"rvrec{p}min", vals.values.min())
        small = vals[[f"{p}_rec_{s}" for s in ("casia_ageing", "crossmatch", "uareu")]]
        M.add(f"rvrecsmall{p}min", small.values.min())
        M.add(f"rvrecsmall{p}max", small.values.max())
    # influence of each subject of the two-subject sources: change in source BA when it is left out
    infl = []
    for p in ("lin", "knn"):
        cols = [c for c in ls.columns if c.startswith(f"{p}_omit_")]
        for _, rw in ls[(ls.erasure == "none") & (ls.cfg == "raw")].iterrows():
            infl += [abs(rw[c] - rw[f"{p}_all"]) for c in cols if np.isfinite(rw[c])]
    M.up("rvomitmax", max(infl), 1)
    M.add("rvomitmean", np.mean(infl))
    six = _pct(r[r.kind == "six_source"], ("lin", "knn")).groupby(["enc", "erasure", "cfg"]).mean(numeric_only=True)
    for era in ("none", "leace", "leace_db"):
        for cfg in ("raw", "rp256"):
            for p in ("lin", "knn"):
                vals = [six.loc[(e, era, cfg), p] for e in ENC]
                nm = f"rvsix{era}{cfg.replace('256', 'q')}{p}"
                M.add(nm + "mean", np.mean(vals))
                M.add(nm + "min", min(vals))
                M.add(nm + "max", max(vals))

    # ---------------- MLP with grouped validation, paired with the main grid's MLP ----------------
    mg = r[r.kind == "mlp_grouped"].copy()
    mg["ba"] = PCT * mg["ba"]
    old = att.set_index(["enc", "seed", "erasure", "cfg", "attr"])[MLP_OLD(att)]
    mg["old"] = [old.loc[(rw.enc, rw.seed, rw.erasure, rw.cfg, rw.attr)] for rw in mg.itertuples()]
    cell = mg.groupby(["enc", "erasure", "cfg", "attr"])[["ba", "old"]].mean()
    d = cell.ba - cell.old
    M.set("rvmlpdmin", signed(d.min(), 1))
    M.set("rvmlpdmax", signed(d.max(), 1))
    M.set("rvmlpdmean", signed(d.mean(), 1))
    M.add("rvmlpabsdmax", d.abs().max())
    ov = _pct(r[r.kind == "mlp_overlap"], ("val_",))
    M.add("rvmlpdupmean", ov.val_dup_frac.mean(), "{:.0f}")
    M.add("rvmlpunitmean", ov.val_unit_frac.mean(), "{:.0f}")
    M.add("rvmlpunitmin", ov.groupby("attr").val_unit_frac.mean().min(), "{:.0f}")
    # does the best probe change? best of (lin, new MLP, kNN) vs best of (lin, old MLP, kNN), raw unerased
    bests = []
    for e in ENC:
        for a in ATTR:
            lin = att[(att.enc == e) & (att.erasure == "none") & (att.cfg == "raw") & (att.attr == a)]
            b_old = max(lin.lin_ba.mean(), lin[MLP_OLD(att)].mean(), lin.knn_ba.mean())
            b_new = max(lin.lin_ba.mean(), cell.loc[(e, "none", "raw", a), "ba"], lin.knn_ba.mean())
            bests.append(b_new - b_old)
    M.set("rvbestdmin", signed(min(bests), 1))
    M.set("rvbestdmax", signed(max(bests), 1))

    # ---------------- device within impression type; impression-type transfer to held-out devices ----------------
    cw = r[r.kind == "dev_crosswalk"].iloc[0]["crosswalk"]
    bytype = {}
    for dev, types in cw.items():
        main = max(types, key=types.get)
        bytype.setdefault(main, []).append((dev, sum(types.values())))
    order = {"roll": "rolled", "plain": "plain", "slap": "slap"}
    M.set("rvcrosswalk", "; ".join(f"{order.get(t, t)}: " + ", ".join(f"{d} ({n})" for d, n in sorted(v))
                                    for t, v in sorted(bytype.items())))
    M.add("rvcwpure", float(all(len(t) == 1 for t in cw.values())), "{:.0f}")
    dw = _pct(r[r.kind == "dev_within_type"], ("lin", "knn")).groupby(["enc", "imp"]).mean(numeric_only=True)
    for ty in sorted(dw.index.get_level_values(1).unique()):
        sub = dw.xs(ty, level=1)
        k = int(round(sub.k.mean()))
        nm = f"rvdw{ty}"
        M.add(nm + "k", k, "{:d}")
        M.add(nm + "chance", PCT / k)
        for p in ("lin", "knn"):
            M.add(nm + p + "min", sub[p].min())
            M.add(nm + p + "max", sub[p].max())
    tr = _pct(r[r.kind == "imp_transfer"], ("lin_", "knn_")).groupby(["enc", "device"]).mean(numeric_only=True)
    te = tr.groupby("enc").mean(numeric_only=True)
    for p in ("lin", "knn"):
        for st in ("heldout", "seen"):
            M.add(f"rvtr{p}{st}min", te[f"{p}_{st}"].min())
            M.add(f"rvtr{p}{st}max", te[f"{p}_{st}"].max())
    M.add("rvtrdevices", tr.groupby("enc").size().mean(), "{:.0f}")

    # ---------------- neighbour overlap ----------------
    nn = _pct(r[r.kind == "nn_overlap"], ("overlap", "label_overlap"))
    no = nn.groupby(["erasure", "cfg"])[["overlap", "label_overlap"]].mean()
    for (era, cfg), rw in no.iterrows():
        nm = f"rvnn{era}{cfg.replace('256', 'q')}"
        M.add(nm + "ov", rw.overlap, "{:.0f}")
        M.add(nm + "lab", rw.label_overlap, "{:.0f}")
    nn.groupby(["erasure", "cfg", "attr"])[["overlap", "label_overlap"]].mean().round(1).to_csv(
        out / "generated" / "neighbour_overlap.csv")

    # ---------------- random-partition clustering nulls ----------------
    nl = r[r.kind == "nmi_null"].groupby("attr").mean(numeric_only=True)
    for a in ATTR:
        M.add(f"rvnull{a}img", nl.loc[a, "nmi_img_mean"], "{:.3f}")
        M.add(f"rvnull{a}fing", nl.loc[a, "nmi_fing_mean"], "{:.3f}")
        M.add(f"rvnull{a}fingp", nl.loc[a, "nmi_fing_p95"], "{:.3f}")


    # ================= round-2 additions (from the same records) =================
    sup_dir = out / "generated" / "supplement"
    sup_dir.mkdir(parents=True, exist_ok=True)
    # equal-size fit: exact size match per split, reductions on the exactly matched splits, effect of a larger fit
    sizes = {int(rw.seed): (rw.n_fit["leace"], rw.n_fit["leace_mA"]) for rw in hv.drop_duplicates("seed").itertuples()}
    exact = sorted(sd for sd, (a0, a1) in sizes.items() if a0 == a1)
    M.add("rvhnexact", len(exact), "{:d}")
    M.add("rvhsizediffmax", max(abs(a1 - a0) for a0, a1 in sizes.values()), "{:d}")
    M.add("rvhsizediffmin", min(abs(a1 - a0) for a0, a1 in sizes.values() if a1 != a0), "{:d}")
    M.add("rvhfitsizeexact", np.mean([sizes[sd][0] for sd in exact]), "{:,.0f}")
    hm3 = hl[hl.seed.isin(exact)].groupby(["enc", "erasure", "cfg", "attr"]).mean(numeric_only=True)

    def red_on(tab, era0, era1, st):
        out_ = []
        for e in ENC:
            for a in ATTR:
                c = CHANCE[a] * PCT
                l0 = tab.loc[(e, era0, "rp256", a), f"lin_{st}"] - c
                l1 = tab.loc[(e, era1, "rp256", a), f"lin_{st}"] - c
                out_.append(PCT * (1 - l1 / l0) if l0 > 0 else np.nan)
        return float(np.nanmean(out_))
    M.add("rvhredaexact", red_on(hm3, "leace", "leace_mA", "a"), "{:.0f}")
    M.add("rvhredbexact", red_on(hm3, "leace", "leace_mA", "b"), "{:.0f}")
    M.add("rvhreddbab", red_on(hm, "leace", "leace_dbA", "b"), "{:.0f}")
    # normalised copies on the gallery, for the attributes that vary there
    gv = (lm.linn_gal - lm.lin_gal).abs()
    M.up("rvnormdiffmaxgalvalid", gv[gv.index.get_level_values(3).isin(["src", "qual"])].max(), 1)

    # per-source verification: EER and TMR with within-source impostors of that source only
    nimg = {}
    for rw in one.itertuples():
        nimg[int(rw.seed)] = {k: v["images"] for k, v in rw.per_source["tgt"].items()}
    rows = []
    for rw in r[r.kind == "verif"].itertuples():
        d = rw._asdict()
        for key, val in d.items():
            if key.startswith("eer_") and key not in ("eer_w",) and isinstance(val, float) and np.isfinite(val):
                srcn = key[len("eer_"):]
                ng = int(d.get(f"ngen_{srcn}"))
                n = nimg[int(rw.seed)][srcn]
                rows.append({"enc": rw.enc, "seed": rw.seed, "erasure": rw.erasure, "cfg": rw.cfg, "source": srcn,
                             "eer": PCT * val, "tar_fmr01": PCT * d.get(f"tar_fmr01_{srcn}"),
                             "n_genuine": ng, "n_impostor": n * (n - 1) // 2 - ng})
    ps = pd.DataFrame(rows)
    ps.round(3).to_csv(sup_dir / "verification_per_source_per_split.csv", index=False)
    psm = ps.groupby(["enc", "erasure", "cfg", "source"]).mean(numeric_only=True).drop(columns="seed")
    psm.insert(0, "n_splits", ps.groupby(["enc", "erasure", "cfg", "source"]).seed.nunique())
    psm.round(2).to_csv(sup_dir / "verification_per_source.csv")
    qual = ps.groupby("source").seed.nunique()
    for sname, k in qual.items():
        M.add(f"rvpsplits{_w(sname)}", k, "{:d}")
        M.set(f"rvpsplits{_w(sname)}word", "zero one two three four five".split()[k])   # counts below ten in words
    psrcs = sorted(ps.source.unique())
    M.set("rvpsources", ", ".join(psrcs))
    for sname in psrcs:
        for e in ENC:
            for era, cfg in (("none", "raw"), ("leace_src", "raw"), ("none", "rp256"), ("leace_db", "rp256")):
                if (e, era, cfg, sname) in psm.index:
                    M.add(f"rvps{e}{era}{cfg.replace('256', 'q')}{_w(sname)}", psm.loc[(e, era, cfg, sname), "eer"], "{:.1f}")
        for era, cfg, base in (("leace_src", "raw", "none"), ("leace_db", "rp256", "none")):
            dd_ = [psm.loc[(e, era, cfg, sname), "eer"] - psm.loc[(e, base, cfg, sname), "eer"] for e in ENC
                   if (e, era, cfg, sname) in psm.index]
            M.set(f"rvpsd{era}{cfg.replace('256', 'q')}{_w(sname)}min", signed(min(dd_), 1))
            M.set(f"rvpsd{era}{cfg.replace('256', 'q')}{_w(sname)}max", signed(max(dd_), 1))
    for era, cfg, base in (("leace_src", "raw", "none"), ("leace_db", "rp256", "none")):
        allv = [psm.loc[(e, era, cfg, sn), "eer"] - psm.loc[(e, base, cfg, sn), "eer"] for e in ENC for sn in psrcs
                if (e, era, cfg, sn) in psm.index and (e, base, cfg, sn) in psm.index]
        M.set(f"rvpsd{era}{cfg.replace('256', 'q')}allmin", signed(min(allv), 1))
        M.set(f"rvpsd{era}{cfg.replace('256', 'q')}allmax", signed(max(allv), 1))
    M.add("rvpsnsources", len(psrcs), "{:d}")
    # composition of false matches at the pooled threshold for FMR 0.1%: share of cross-source impostors
    vfr = r[r.kind == "verif"].copy()
    vfr["fm_w"] = vfr.fmr_w_thr * vfr.n_imp_w
    vfr["fm_c"] = vfr.fmr_c_thr * vfr.n_imp_c
    vfr["share_c"] = PCT * vfr.fm_c / (vfr.fm_w + vfr.fm_c)
    sc = vfr.groupby(["enc", "erasure", "cfg"]).share_c.mean()
    for era, cfg in (("none", "raw"), ("leace_src", "raw"), ("none", "rp256"), ("leace_db", "rp256")):
        vals = [sc.loc[(e, era, cfg)] for e in ENC]
        M.add(f"rvshare{era}{cfg.replace('256', 'q')}min", min(vals))
        M.add(f"rvshare{era}{cfg.replace('256', 'q')}max", max(vals))

    # best of the three probes with the grouped MLP, over the four tested settings
    ball = []
    for e in ENC:
        for era in ("none", "leace_db"):
            for cfg in ("raw", "rp256"):
                for a in ATTR:
                    sub = att[(att.enc == e) & (att.erasure == era) & (att.cfg == cfg) & (att.attr == a)]
                    b_old = max(sub.lin_ba.mean(), sub[MLP_OLD(att)].mean(), sub.knn_ba.mean())
                    b_new = max(sub.lin_ba.mean(), cell.loc[(e, era, cfg, a), "ba"], sub.knn_ba.mean())
                    ball.append(b_new - b_old)
    M.set("rvbestdallmin", signed(min(ball), 1))
    M.set("rvbestdallmax", signed(max(ball), 1))
    M.add("rvmlpunitpct", ov.val_unit_frac.mean(), "{:.1f}")

    # per-split support and source recall (supplement)
    srow = []
    for rw in one.itertuples():
        for part_, d in rw.per_source.items():
            for sname, v in d.items():
                srow.append({"seed": rw.seed, "set": part_, "source": sname, **v})
    pd.DataFrame(srow).to_csv(sup_dir / "support_per_split.csv", index=False)
    arow = []
    for rw in one.itertuples():
        d = rw._asdict()
        for set_ in ("tgt", "gal", "qry", "atk"):
            for a in ATTR:
                v = d[f"{a}_{set_}"]
                arow.append({"seed": rw.seed, "set": set_, "attr": a, "images": v["images"], "fingers": v["fingers"],
                             "n_classes": len(v["classes"]),
                             "classes": ";".join(f"{k}:{n}" for k, n in sorted(v["classes"].items()))})
    pd.DataFrame(arow).to_csv(sup_dir / "support_by_attribute_per_split.csv", index=False)
    rrow = []
    for rw in ls.itertuples():
        d = rw._asdict()
        for sname in srcs:
            n = nimg[int(rw.seed)].get(sname, 0)
            for p in ("lin", "knn"):
                rec_ = d.get(f"{p}_rec_{sname}")
                if rec_ is None or not np.isfinite(rec_):
                    continue
                rrow.append({"enc": rw.enc, "seed": rw.seed, "erasure": rw.erasure, "cfg": rw.cfg, "probe": p,
                             "source": sname, "n_images": n, "recall": round(rec_, 2),
                             "correct": int(round(rec_ / PCT * n))})
    rr = pd.DataFrame(rrow)
    rr.to_csv(sup_dir / "source_recall_per_split.csv", index=False)
    # paired ctrl-vit recall of the two-subject sources, DEF fit to DB fit (linear probe, RP-256)
    rcm = rr.groupby(["enc", "erasure", "cfg", "probe", "source"]).recall.mean()
    for sname in ("casia_ageing", "crossmatch", "uareu"):
        for era in ("leace", "leace_db"):
            M.add(f"rvctrlrec{era}{sname}", rcm.loc[("ctrlvit", era, "rp256", "lin", sname)])

    lm.round(2).to_csv(out / "generated" / "revision_leakage.csv")
    hm.round(2).to_csv(out / "generated" / "revision_halves.csv")


def revision2(M, path, att, out: Path, ENC, ATTR, signed) -> None:
    """Round-2 analyses: out-of-fold affine vs intercept-only cross-entropy on named populations, and the exact
    early-stopping split of the original MLP probe."""
    r = pd.DataFrame([json.loads(ln) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for ln in open(f)])
    sup_dir = out / "generated" / "supplement"
    sup_dir.mkdir(parents=True, exist_ok=True)
    # ---- cross-entropy: relative gain of the affine predictor over the intercept-only predictor (percent)
    ce = r[r.kind == "ce"].copy()
    ce["gain"] = PCT * ce.dce / ce.ce_con
    ce.round(4).to_csv(sup_dir / "cross_entropy_per_split.csv", index=False)
    per_enc = ce.groupby(["erasure", "pop", "enc"]).gain.mean()
    tab = per_enc.groupby(level=[0, 1]).agg(["mean", "min", "max"])
    tab.round(2).to_csv(sup_dir / "cross_entropy_summary.csv")
    for (era, pop), rw in tab.iterrows():
        nm = f"rvce{era.lower()}{pop}"
        M.set(nm + "mean", signed(rw["mean"], 1))
        M.set(nm + "min", signed(rw["min"], 1))
        M.set(nm + "max", signed(rw["max"], 1))
    by_attr = ce.groupby(["erasure", "pop", "attr"]).gain.mean()
    for (era, pop, a), v in by_attr.items():
        if np.isfinite(v):
            M.set(f"rvce{era.lower()}{pop}{a}", signed(v, 1))
    M.add("rvcesplits", ce.seed.nunique(), "{:d}")
    ce["left_out"] = PCT * (1 - ce.n / ce.n_rows)
    lo = ce[ce.left_out > 0]
    if set(lo.attr) - {"src"}:
        raise SystemExit("rows left out for an attribute other than the source: update the text")
    M.add("rvceleftcells", len(lo), "{:d}")
    M.add("rvcecells", len(ce), "{:d}")
    M.up("rvceleftmax", lo.left_out.max(), 1)
    # ---- exact early-stopping split of the original MLP probe
    ms = r[r.kind == "mlp_split"].copy()
    if ms.empty:
        return
    old = att.set_index(["enc", "seed", "erasure", "cfg", "attr"])[MLP_OLD(att)]
    ms["pair_diff"] = [abs(PCT * rw.mlp_ba - old.loc[(rw.enc, rw.seed, rw.erasure, rw.cfg, rw.attr)])
                       for rw in ms.itertuples()]
    ms.round(5).to_csv(sup_dir / "mlp_original_split.csv", index=False)
    M.add("rvmlpsplitpairdiff", ms.pair_diff.max(), "{:.1g}")
    M.add("rvmlpsplitcopy", PCT * ms.val_rows_with_copy.mean(), "{:.0f}")
    M.add("rvmlpsplitcopymin", PCT * ms.val_rows_with_copy.min(), "{:.0f}")
    M.add("rvmlpsplitcopymax", PCT * ms.val_rows_with_copy.max(), "{:.0f}")
    M.add("rvmlpsplitunit", PCT * ms.val_rows_unit_shared.mean(), "{:.1f}")
    M.add("rvmlpsplitunitmin", PCT * ms.val_rows_unit_shared.min(), "{:.1f}")
    M.add("rvmlpsplitsharedimg", ms.n_shared_images.mean(), "{:,.0f}")
    M.add("rvmlpsplitvalimg", ms.n_val_images.mean(), "{:,.0f}")
    M.add("rvmlpsplitsharedunit", ms.n_shared_units.mean(), "{:,.0f}")
    M.add("rvmlpsplitvalunit", ms.n_val_units.mean(), "{:,.0f}")
    M.add("rvmlpsplitn", len(ms), "{:d}")
