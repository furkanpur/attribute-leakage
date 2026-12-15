"""Macros (prefix xb), supplement CSVs, table rows and the ctrl-vit confusion figure from run_extra2.py results.

Called from aggregate.py as aggregate(results_dir, out, M). Unless stated otherwise a table cell is the mean over
the encoders with the standard deviation over the five splits (the mean over encoders is taken within each split);
balanced accuracies, precisions, recalls, F1 scores and rates are in percent. The random-gallery values average the
random draws of each split before that.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:                                         # imported as a package module (tests, PYTHONPATH=/work)
    from scripts.aggregate import ATTR, ATTR_NAME, CHANCE, ENC, ENC_COLOR, ENC_NAME, SRC_NAME, fmt_msd, signed, word
except ImportError:                          # imported from aggregate.py run as a script (scripts/ on sys.path)
    from aggregate import ATTR, ATTR_NAME, CHANCE, ENC, ENC_COLOR, ENC_NAME, SRC_NAME, fmt_msd, signed, word

PCT = 100.0
N_SPLITS = 5
PROBES3 = (("lin", "Linear"), ("mlp", "MLP"), ("knn", "$k$-NN"))
PROBES2 = (("lin", "Linear"), ("knn", "$k$-NN"))
ERA_SHORT = {"none": "none", "leace": "def", "leace_gal": "gal", "leace_db": "db"}
CFG_SHORT = {"raw": "raw", "rp256": "rpq"}
SRC_SHORT = {"casia_v5": "CASIA-V5", "polyu_cross": "PolyU", "sd302": "SD302", "sd301": "SD301",
             "fvc2000": "FVC2000", "fvc2002": "FVC2002", "casia_ageing": "CASIA-Age", "uareu": "U.are.U",
             "crossmatch": "CrossMatch"}
IMP_NAME = {"roll": "rolled", "plain": "plain", "slap": "slap"}
FOCUS = "ctrlvit"
STATE: dict = {}                             # set by aggregate(): the results folder (its parent holds corpus stats)


def class_name(attr: str, k: str, short: bool = False) -> str:
    if attr == "src":
        return (SRC_SHORT if short else SRC_NAME).get(k, k)
    if attr == "imp":
        return IMP_NAME.get(k, k)
    if attr == "qual":
        return {"q1_low": "low", "q2_mid": "mid", "q3_high": "high"}.get(k, k)
    return k


def load_x2(path) -> pd.DataFrame:
    rows = [json.loads(ln) for f in sorted(glob.glob(str(Path(path) / "x2_*.jsonl"))) for ln in open(f)]
    return pd.DataFrame(rows)


_PM_SD = re.compile(r"(\$\\pm\$)(\d+)(?=\.)")


def align_pm(lines: list[str]) -> list[str]:
    """Pad the standard deviation of every 'mean {\\scriptsize +-sd}' cell with \\phantom{0} to the widest integer
    part of its column, so that in a right-aligned column the means line up when some deviations reach 10. The padding
    goes before the +- sign, which stays attached to its number ('97.2  +-1.8' rather than '97.2 +- 1.8')."""
    width: dict[int, int] = {}
    for ln in lines:
        for j, cell in enumerate(ln.split(" & ")):
            for m in _PM_SD.finditer(cell):
                width[j] = max(width.get(j, 0), len(m.group(2)))
    out = []
    for ln in lines:
        cells = ln.split(" & ")
        for j, cell in enumerate(cells):
            w = width.get(j, 0)
            cells[j] = _PM_SD.sub(lambda m: (r"\phantom{" + "0" * (w - len(m.group(2))) + "}"
                                             if len(m.group(2)) < w else "") + m.group(1) + m.group(2), cell)
        out.append(" & ".join(cells))
    return out


def _cell_signed(m, s, nd=1):
    return f"{signed(m, nd)}\\,{{\\scriptsize$\\pm${s:.{nd}f}}}"


def _ms(frame: pd.DataFrame, col: str, encs) -> tuple[float, float]:
    """Mean over encoders within each split, then mean and SD over splits."""
    if frame.groupby("seed").enc.nunique().min() != len(encs):
        raise SystemExit(f"incomplete encoder set for {col}")
    per_split = frame.groupby("seed")[col].mean()
    return float(per_split.mean()), float(per_split.std())


def _cell(frame, col, encs, nd=1):
    if frame.empty or frame[col].isna().any():
        return "--"
    m, s = _ms(frame, col, encs)
    return fmt_msd(m, s, nd)


def _check_jobs(df: pd.DataFrame, what: str, strict: bool) -> tuple[list, list]:
    jobs = set(map(tuple, df[["enc", "seed"]].drop_duplicates().to_numpy().tolist()))
    encs = [e for e in ENC if e in {j[0] for j in jobs}]
    seeds = sorted({int(j[1]) for j in jobs})
    if strict and (encs != ENC or seeds != list(range(N_SPLITS)) or len(jobs) != len(ENC) * N_SPLITS):
        raise SystemExit(f"{what}: results incomplete ({len(jobs)} jobs)")
    if len(jobs) != len(encs) * len(seeds):
        raise SystemExit(f"{what}: jobs are not a full encoder x split grid")
    return encs, seeds


def aggregate(results_dir, out, M, strict: bool = True) -> None:
    out = Path(out)
    gen = out / "generated"
    sup = gen / "supplement"
    sup.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    STATE["results_dir"] = str(results_dir)
    r = load_x2(results_dir)
    if r.empty:
        raise SystemExit(f"no run_extra2 results in {results_dir}")
    what = set(r["what"].dropna())
    for w in ("perclass", "devpairs", "randgallery", "deftertiles", "dupscreen"):
        if w not in what:
            if strict:
                raise SystemExit(f"run_extra2 results lack --what {w}")
            continue
        {"perclass": _perclass, "devpairs": _devpairs, "randgallery": _randgallery, "deftertiles": _deftertiles,
         "dupscreen": _dupscreen}[w](r[r["what"] == w], out, M, strict)


# ----------------------------------------------------------------------------------------------------------------------
# Per-class metrics (R3-21)
# ----------------------------------------------------------------------------------------------------------------------
def _perclass(r, out, M, strict):
    pc = r[r.kind == "perclass"].copy()
    encs, seeds = _check_jobs(pc, "perclass", strict)
    for col in ("macro_p", "macro_r", "macro_f1", "ba"):
        pc[col] = PCT * pc[col]
    keys = ["enc", "erasure", "cfg", "attr", "probe"]
    agg = pc.groupby(keys)[["macro_p", "macro_r", "macro_f1"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "generated" / "supplement" / "perclass_macro.csv", index=False, float_format="%.2f")
    # per-class values (mean and SD over splits) and confusion counts summed over splits
    rows, conf, summed = [], [], {}
    for k, g in pc.groupby(keys):
        cls = g.iloc[0]["classes"]
        P, R, F, S = (np.array(g[c].tolist(), float) for c in ("precision", "recall", "f1", "support"))
        cm = np.sum(np.array(g["confusion"].tolist(), dtype=np.int64), axis=0)
        summed[k] = (cls, cm)
        for j, cl in enumerate(cls):
            have = S[:, j] > 0
            rows.append({**dict(zip(keys, k)), "class": cl, "support_mean": S[:, j].mean(),
                         "n_splits_present": int(have.sum()),
                         **{f"{nm}_{st}": (PCT * fn(V[have, j]) if have.sum() > (st == "std") else np.nan)
                            for nm, V in (("precision", P), ("recall", R), ("f1", F))
                            for st, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1)))}})
            for jj, cp in enumerate(cls):
                conf.append({**dict(zip(keys, k)), "true": cl, "pred": cp, "count": int(cm[j, jj])})
    pd.DataFrame(rows).to_csv(out / "generated" / "supplement" / "perclass_classes.csv", index=False,
                              float_format="%.2f")
    pd.DataFrame(conf).to_csv(out / "generated" / "supplement" / "perclass_confusion_summed.csv", index=False)

    # table rows: macro-averaged P / R / F1, raw (no erasure) and LEACE (DB) + RP-256
    conds = (("none", "raw"), ("leace_db", "rp256"))
    lines = []
    for i, a in enumerate(ATTR):
        for kk, (p, lab) in enumerate(PROBES3):
            cells = [f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})" if kk == 0 else "", lab]
            for era, cfg in conds:
                sel = pc[(pc.erasure == era) & (pc.cfg == cfg) & (pc.attr == a) & (pc.probe == p)]
                cells += [_cell(sel, col, encs) for col in ("macro_p", "macro_r", "macro_f1")]
            lines.append(" & ".join(cells) + r" \\")
        if i < len(ATTR) - 1:
            lines.append(r"\addlinespace")
    (out / "generated" / "tab_s_perclass_rows.tex").write_text("\n".join(align_pm(lines)) + "\n")

    # macros: macro F1 (mean over encoders and splits)
    for era, cfg, nm in (("none", "raw", "raw"), ("leace_db", "rp256", "db")):
        for a in ATTR:
            for p, _ in PROBES3:
                sel = pc[(pc.erasure == era) & (pc.cfg == cfg) & (pc.attr == a) & (pc.probe == p)]
                M.add(f"xbpc{nm}{a}{p}fone", _ms(sel, "macro_f1", encs)[0])
    # headline: ctrl-vit k-NN per-class recall from the confusion counts summed over splits
    focus = FOCUS if FOCUS in encs else encs[0]
    for a in ATTR:
        for era, cfg, nm in (("none", "raw", "raw"), ("leace_db", "rp256", "db")):
            cls, cm = summed[(focus, era, cfg, a, "knn")]
            sup_ = cm.sum(1)
            rec = np.where(sup_ > 0, np.diag(cm) / np.maximum(sup_, 1), np.nan)
            jmin, jmax = int(np.nanargmin(rec)), int(np.nanargmax(rec))
            M.add(f"xbpcheadline{a}{nm}minrec", PCT * rec[jmin])
            M.set(f"xbpcheadline{a}{nm}minrecclass", class_name(a, cls[jmin]))
            M.add(f"xbpcheadline{a}{nm}maxrec", PCT * rec[jmax])
            M.set(f"xbpcheadline{a}{nm}maxrecclass", class_name(a, cls[jmax]))
    # the largest per-class recall left after LEACE (DB) + RP-256, over encoders, probes, attributes and classes
    cand = []                                  # (recall, encoder, probe, attribute, class, chance, precision)
    for (e, era, cfg, a, p), (cls, cm) in summed.items():
        if (era, cfg) != ("leace_db", "rp256"):
            continue
        sup_ = cm.sum(1)
        rec = np.where(sup_ > 0, np.diag(cm) / np.maximum(sup_, 1), -1.0)
        prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
        for j in range(len(cls)):
            cand.append((rec[j], e, p, a, cls[j], 1.0 / int((sup_ > 0).sum()), prec[j]))
    top = max(c[0] for c in cand)
    ties = sorted([c for c in cand if np.isclose(c[0], top)], key=lambda c: ENC.index(c[1]))
    if len({(c[2], c[3], c[4]) for c in ties}) == 1:   # same probe, attribute and class: list the encoders
        c0 = ties[0]
        where = (" and ".join(ENC_NAME[c[1]] for c in ties) +
                 f", {dict(PROBES3)[c0[2]]}, {ATTR_NAME[c0[3]]} class {class_name(c0[3], c0[4])}")
    else:
        where = "; ".join(f"{ENC_NAME[c[1]]}, {dict(PROBES3)[c[2]]}, {ATTR_NAME[c[3]]} class {class_name(c[3], c[4])}"
                          for c in ties)
    if len({c[5] for c in ties}) != 1:
        raise SystemExit("per-class headline: tied classes with different chance levels")
    M.add("xbpcheadlinedbrecmax", PCT * top)
    M.set("xbpcheadlinedbrecmaxwhere", where)
    M.add("xbpcheadlinedbrecmaxchance", PCT * ties[0][5])
    M.set("xbpcheadlinedbrecmaxprec", " and ".join(f"{PCT * c[6]:.1f}\\%" for c in ties))
    _confusion_figure(summed, focus, out)
    _confusion_figure(summed, focus, out, attrs=("imp", "qual"), name=f"fig_confusion_{FOCUS}_impqual",
                      figsize=(5.6, 5.0))
    # per-class precision, recall and F1 of the focus encoder's k-NN probe (mean +- SD over the splits)
    per = pd.DataFrame(rows)
    lines = []
    for i, a in enumerate(ATTR):
        base = per[(per.enc == focus) & (per.attr == a) & (per.probe == "knn")]
        classes = list(summed[(focus, "none", "raw", a, "knn")][0])
        if a == "src":       # the order of the article's sources table (SRC_NAME); other names follow unchanged
            rank = {s: k for k, s in enumerate(SRC_NAME)}
            classes = sorted(classes, key=lambda s: (rank.get(s, len(rank)), classes.index(s)))
        for kk, cl in enumerate(classes):
            cells = [f"{ATTR_NAME[a]} ({PCT / len(summed[(focus, 'none', 'raw', a, 'knn')][0]):.1f})" if kk == 0
                     else "", class_name(a, cl)]
            for era, cfg in conds:
                rr = base[(base.erasure == era) & (base.cfg == cfg) & (base["class"] == cl)]
                if len(rr) != 1:
                    raise SystemExit(f"per-class table: missing {focus} {era} {cfg} {a} {cl}")
                rr = rr.iloc[0]
                cells += [fmt_msd(rr[f"{m}_mean"], rr[f"{m}_std"]) if np.isfinite(rr[f"{m}_std"]) else "--"
                          for m in ("precision", "recall", "f1")]
            lines.append(" & ".join(cells) + r" \\")
        if i < len(ATTR) - 1:
            lines.append(r"\addlinespace")
    (out / "generated" / "tab_s_perclass_focus_rows.tex").write_text("\n".join(align_pm(lines)) + "\n")
    # device code of the focus encoder (raw, no erasure): recall of the two codes with atypical image size (G, K)
    # and the mean recall of the other eight codes (mean over splits, then over codes)
    for pr in ("lin", "knn"):
        d = per[(per.enc == focus) & (per.erasure == "none") & (per.cfg == "raw") & (per.attr == "dev")
                & (per.probe == pr)].set_index("class")["recall_mean"]
        for cl in ("G", "K"):
            M.add(f"xbpcdev{pr}rec{cl.lower()}", d.loc[cl], "{:.1f}")
        M.add(f"xbpcdev{pr}recrest", d.drop(["G", "K"]).mean(), "{:.1f}")
        M.add(f"xbpcdev{pr}recrestmin", d.drop(["G", "K"]).min(), "{:.1f}")
        M.add(f"xbpcdev{pr}recrestmax", d.drop(["G", "K"]).max(), "{:.1f}")
    # where the focus encoder's k-NN source leakage sits after DB-fitted LEACE and RP-256 (mean over splits, as in
    # the per-class table): the two classes with the highest recall, and the classes whose precision lies below
    # 100/K, i.e. whose predictions are right less often than a uniform guess would be
    d = per[(per.enc == focus) & (per.erasure == "leace_db") & (per.cfg == "rp256") & (per.attr == "src")
            & (per.probe == "knn")].set_index("class")
    top = d.recall_mean.sort_values(ascending=False)
    for i, nm in enumerate(("first", "second")):
        cl = top.index[i]
        M.add(f"xbpcsrcdb{nm}rec", d.loc[cl, "recall_mean"])
        M.add(f"xbpcsrcdb{nm}prec", d.loc[cl, "precision_mean"])
        M.set(f"xbpcsrcdb{nm}class", class_name("src", cl))
    low = d[d.precision_mean < PCT / len(d)]
    M.add("xbpcsrcdblowprecn", len(low), "{:d}")
    M.set("xbpcsrcdblowprecnword", NUMWORD[len(low)])
    if len(low):
        M.add("xbpcsrcdblowprecmin", low.precision_mean.min())
        M.add("xbpcsrcdblowprecmax", low.precision_mean.max())
        M.add("xbpcsrcdblowrecmin", low.recall_mean.min())
        M.add("xbpcsrcdblowrecmax", low.recall_mean.max())


# size of the numbers in the confusion cells (figure points); the article prints the source and device figure at
# 0.8 of a 43 pc text width, a scale of about 0.91, so 8.5 pt prints at about 7.8 pt
CELL_PT = 8.5


def _confusion_figure(summed, focus, out, attrs=("src", "dev"), name=None, figsize=(7.13, 6.9)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                         "legend.fontsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333",
                         "ytick.color": "#333333", "axes.labelcolor": "#111111"})
    conds = (("none", "raw", "No erasure, raw"), ("leace_db", "rp256", "LEACE (DB) + RP-256"))
    from matplotlib.colors import LinearSegmentedColormap
    # sequential scale from white to the encoder's colour in the article's palette; dark cell text stays readable
    # on every shade (contrast of #222222 on the full colour above 7:1)
    cmap = LinearSegmentedColormap.from_list(f"{focus}_seq", ["#FFFFFF", ENC_COLOR[focus]])
    fig, axes = plt.subplots(len(attrs), 2, figsize=figsize)
    im = None
    for i, a in enumerate(attrs):
        for j, (era, cfg, title) in enumerate(conds):
            ax = axes[i, j]
            cls, cm = summed[(focus, era, cfg, a, "knn")]
            sup_ = cm.sum(1, keepdims=True)
            share = np.where(sup_ > 0, PCT * cm / np.maximum(sup_, 1), np.nan)
            im = ax.imshow(share, cmap=cmap, vmin=0, vmax=100, aspect="equal")
            names = [class_name(a, k, short=True) for k in cls]
            ax.set_xticks(range(len(cls)))
            ax.set_yticks(range(len(cls)))
            ax.set_xticklabels(names, rotation=60 if a == "src" else 0, ha="right" if a == "src" else "center")
            # the right column repeats the classes of the left one; its labels would overlap the left matrix
            assert j == 0 or list(cls) == list(summed[(focus, conds[0][0], conds[0][1], a, "knn")][0])
            ax.set_yticklabels(names if j == 0 else [])
            for yy in range(len(cls)):
                for xx in range(len(cls)):
                    v = share[yy, xx]
                    if np.isfinite(v) and round(v) >= 1:
                        ax.text(xx, yy, f"{v:.0f}", ha="center", va="center", fontsize=CELL_PT, color="#222222")
            ax.tick_params(length=2)
            if i == 0:
                ax.set_title(title, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{ATTR_NAME[a]}: true class")
            ax.set_xlabel("predicted class")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("share of the true class (%)")
    cb.outline.set_linewidth(0.6)
    fig.savefig(out / "figures" / f"{name or f'fig_confusion_{FOCUS}'}.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# Device pairs within an impression type (R3-11)
# ----------------------------------------------------------------------------------------------------------------------
NUMWORD = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
           "thirteen", "fourteen", "fifteen")


def above_chance(x, chance: float) -> bool:
    """Lower end of the 95% t-interval over splits above chance (the rule of aggregate_ablation.above)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return False
    return bool(x.mean() - stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) > chance)


def _devpairs(r, out, M, strict):
    dp = r[r.kind == "devpairs"].copy()
    encs, seeds = _check_jobs(dp, "devpairs", strict)
    for col in ("lin", "knn"):
        dp[col] = PCT * dp[col]
    keys = ["enc", "cfg", "imp", "pair"]
    agg = dp.groupby(keys).agg(lin_mean=("lin", "mean"), lin_std=("lin", "std"), knn_mean=("knn", "mean"),
                               knn_std=("knn", "std"), n_tr_a=("n_tr_a", "mean"), n_tr_b=("n_tr_b", "mean"),
                               n_te_a=("n_te_a", "mean"), n_te_b=("n_te_b", "mean")).reset_index()
    agg.to_csv(out / "generated" / "supplement" / "devpairs.csv", index=False, float_format="%.2f")
    pairs = dp[["imp", "pair"]].drop_duplicates().sort_values(["imp", "pair"]).to_numpy().tolist()
    lines = []
    prev = None
    for ty, pair in pairs:
        if prev is not None and ty != prev:
            lines.append(r"\addlinespace")
        sel = dp[(dp.imp == ty) & (dp.pair == pair)]
        n = sel[sel.cfg == "raw"].groupby("seed")[["n_tr_a", "n_tr_b", "n_te_a", "n_te_b"]].first().mean()
        a_, b_ = pair.split("-")
        cells = [IMP_NAME.get(ty, ty) if ty != prev else "", f"{a_} vs {b_}",
                 f"{n.n_tr_a:.0f}/{n.n_tr_b:.0f}", f"{n.n_te_a:.0f}/{n.n_te_b:.0f}"]
        for cfg in ("raw", "rp256"):
            for p, _ in PROBES2:
                cells.append(_cell(sel[sel.cfg == cfg], p, encs))
        fsel = sel[(sel.enc == (FOCUS if FOCUS in encs else encs[0])) & (sel.cfg == "raw")]
        for p, _ in PROBES2:                 # the focus encoder alone, raw: mean +- SD over splits
            v = fsel[p].astype(float)
            cells.append("--" if v.isna().any() or v.empty else fmt_msd(v.mean(), v.std()))
        lines.append(" & ".join(cells) + r" \\")
        prev = ty
    (out / "generated" / "tab_devpairs_rows.tex").write_text("\n".join(align_pm(lines)) + "\n")

    em = dp.groupby(["enc", "cfg", "pair"])[["lin", "knn"]].mean()          # encoder means over splits
    M.add("xbdpnpairs", len(pairs), "{:d}")
    M.add("xbdpnother", len([p for p in pairs if p[1] != "U-V"]), "{:d}")
    if "U-V" in {p[1] for p in pairs}:
        focus = FOCUS if FOCUS in encs else encs[0]
        for cfg in ("raw", "rp256"):
            for p, _ in PROBES2:
                v = em.xs(("U-V"), level="pair").xs(cfg, level="cfg")[p]
                M.add(f"xbuv{CFG_SHORT[cfg]}{p}", v.loc[focus])
                M.add(f"xbuv{CFG_SHORT[cfg]}{p}min", v.min())
                M.add(f"xbuv{CFG_SHORT[cfg]}{p}max", v.max())
                # above chance (50 %) over the splits: number of encoders, and ctrl-vit's status as a phrase
                ab = {e: above_chance(dp[(dp.enc == e) & (dp.cfg == cfg) & (dp.pair == "U-V")][p], 50.0)
                      for e in v.index}
                M.set(f"xbuv{CFG_SHORT[cfg]}{p}aboveword", NUMWORD[sum(ab.values())])
                M.set(f"xbuv{CFG_SHORT[cfg]}{p}ctrlstatus", "above chance" if ab[focus] else "not above chance")
    elif strict:
        raise SystemExit("devpairs: no U-V pair")
    other = em[em.index.get_level_values("pair") != "U-V"]
    for cfg in ("raw", "rp256"):
        o = other.xs(cfg, level="cfg")
        for p, _ in PROBES2:
            M.add(f"xbdpother{CFG_SHORT[cfg]}{p}min", o[p].min())
            M.add(f"xbdpother{CFG_SHORT[cfg]}{p}max", o[p].max())
            oc = o.xs(FOCUS if FOCUS in encs else encs[0], level="enc")[p]
            M.add(f"xbdpotherctrl{CFG_SHORT[cfg]}{p}min", oc.min())
            M.add(f"xbdpotherctrl{CFG_SHORT[cfg]}{p}max", oc.max())
            fc = FOCUS if FOCUS in encs else encs[0]
            n_ab = sum(above_chance(dp[(dp.enc == fc) & (dp.cfg == cfg) & (dp.pair == pr)][p], 50.0)
                       for pr in oc.index)
            M.set(f"xbdpotherctrl{CFG_SHORT[cfg]}{p}aboveword", NUMWORD[n_ab] if n_ab < len(oc) else "all")
    if "R-S" in {pr for _, pr in pairs}:   # the two slap codes: same scanner model as U and V (R) against another (S)
        for cfg in ("raw", "rp256"):
            for p, _ in PROBES2:
                v = em.xs("R-S", level="pair").xs(cfg, level="cfg")[p]
                M.add(f"xbdprs{CFG_SHORT[cfg]}{p}min", v.min())
                M.add(f"xbdprs{CFG_SHORT[cfg]}{p}max", v.max())


# ----------------------------------------------------------------------------------------------------------------------
# Random gallery (R1-7, R3-23)
# ----------------------------------------------------------------------------------------------------------------------
def _randgallery(r, out, M, strict):
    lk = r[r.kind == "rg_leak"].copy()
    encs, seeds = _check_jobs(lk, "randgallery", strict)
    cols = [f"{p}_{s}" for p in ("lin", "knn") for s in ("all", "gal", "qry")]
    for col in cols:
        lk[col] = PCT * lk[col]
    keys = ["enc", "seed", "erasure", "cfg", "attr"]
    rnd = lk[lk.draw != "first"]
    lk_r = rnd.groupby(keys)[cols + ["k_gal"]].agg({**{c: "mean" for c in cols}, "k_gal": "min"}).reset_index()
    lk_f = lk[lk.draw == "first"].set_index(keys)
    ndraw = rnd.draw.nunique()
    csv = lk_r.groupby(["enc", "erasure", "cfg", "attr"])[cols].agg(["mean", "std"])
    csv.columns = [f"{a}_{b}" for a, b in csv.columns]
    csv.reset_index().to_csv(out / "generated" / "supplement" / "randgallery_leak.csv", index=False,
                             float_format="%.2f")

    lines = []
    for i, a in enumerate(ATTR):
        # balanced accuracy averages the recall over the classes present: with one of the K trained classes missing
        # from a drawn gallery, chance lies between 1/K and 1/(K-1)
        k_all, k_min = round(1 / CHANCE[a]), int(lk_r[lk_r.attr == a].k_gal.min())
        head = (f"{ATTR_NAME[a]} ({PCT / k_all:.1f}--{PCT / k_min:.1f})" if 1 < k_min < k_all
                else f"{ATTR_NAME[a]} ({PCT * CHANCE[a]:.1f})")
        for kk, (p, lab) in enumerate(PROBES2):
            cells = [head if kk == 0 else "", lab]
            for era in ("none", "leace", "leace_gal", "leace_db"):
                sel = lk_r[(lk_r.erasure == era) & (lk_r.cfg == "rp256") & (lk_r.attr == a)]
                for st in ("gal", "qry"):
                    if st == "gal" and (sel.k_gal < 2).any():
                        cells.append("--")
                    else:
                        cells.append(_cell(sel, f"{p}_{st}", encs))
            lines.append(" & ".join(cells) + r" \\")
        if i < len(ATTR) - 1:
            lines.append(r"\addlinespace")
    (out / "generated" / "tab_s_randgallery_rows.tex").write_text("\n".join(align_pm(lines)) + "\n")

    M.add("xbrgdraws", ndraw, "{:d}")
    M.set("xbrgdrawsword", NUMWORD[ndraw])
    for era in ("none", "leace", "leace_gal", "leace_db"):
        for a in ATTR:
            sel = lk_r[(lk_r.erasure == era) & (lk_r.cfg == "rp256") & (lk_r.attr == a)]
            for st in ("gal", "qry"):
                for p, _ in PROBES2:
                    M.add(f"xbrg{st}{ERA_SHORT[era]}{a}{p}", _ms(sel, f"{p}_{st}", encs)[0])
    # GAL - DEF on the queries (linear, RP-256), per encoder and split
    piv = lk_r[lk_r.cfg == "rp256"].set_index(keys)
    for a in ATTR:
        d = np.array([piv.loc[(e, s, "leace_gal", "rp256", a), "lin_qry"] - piv.loc[(e, s, "leace", "rp256", a), "lin_qry"]
                      for e in encs for s in seeds])
        M.set(f"xbrggaldefqry{a}mean", signed(d.mean(), 1))
        per_split = d.reshape(len(encs), len(seeds)).mean(axis=0)    # encoder mean per split, as elsewhere
        M.add(f"xbrggaldefqry{a}sd", per_split.std(ddof=1) if len(per_split) > 1 else 0.0)
        M.add(f"xbrggaldefqry{a}neg", int((d < 0).sum()), "{:d}")
        M.add(f"xbrggaldefqry{a}n", len(d), "{:d}")
    # random minus first-image gallery on the gallery images, unerased RP-256, linear (attributes that vary in both)
    for a in ("src", "qual"):
        d = [piv.loc[(e, s, "none", "rp256", a), "lin_gal"] - lk_f.loc[(e, s, "none", "rp256", a), "lin_gal"]
             for e in encs for s in seeds]
        M.set(f"xbrgvsfirstgal{a}mean", signed(float(np.mean(d)), 1))

    # gallery composition (the same for every encoder)
    co = r[r.kind == "rg_composition"].copy()
    co = co[co.enc == encs[0]]
    co["sd302_gal"] = [sum(v.values()) for v in co["dev_classes"]]
    co[["seed", "draw", "gallery_seed", "n_gal", "n_qry", "src_k", "dev_k", "imp_k", "qual_k", "sd302_gal"]].to_csv(
        out / "generated" / "supplement" / "randgallery_composition.csv", index=False)
    cr = co[co.draw != "first"]
    for a in ("dev", "imp"):
        M.add(f"xbrg{a}nmin", int(cr[f"{a}_k"].min()), "{:d}")
        M.add(f"xbrg{a}nmax", int(cr[f"{a}_k"].max()), "{:d}")
        if a == "imp":                       # "all three impression types" in the text
            M.set(f"xbrg{a}nmaxword", NUMWORD[int(cr[f"{a}_k"].max())])
        M.add(f"xbrg{a}nfirst", int(co[co.draw == "first"][f"{a}_k"].max()), "{:d}")
    M.add("xbrgsdgalmin", int(cr.sd302_gal.min()), "{:d}")
    M.add("xbrgsdgalmax", int(cr.sd302_gal.max()), "{:d}")

    # utility: random vs first-image gallery (unerased) and the gallery-fitted eraser vs none (random gallery)
    ut = r[r.kind == "rg_utility"].copy()
    for col in ("eer", "tar_fmr01", "rank1", "hnsw_rank1"):
        ut[col] = PCT * ut[col]
    ur = ut[ut.draw != "first"].groupby(["enc", "seed", "erasure", "cfg"])[["eer", "tar_fmr01", "rank1", "hnsw_rank1"]].mean()
    uf = ut[ut.draw == "first"].set_index(["enc", "seed", "erasure", "cfg"])
    ucsv = ur.groupby(["enc", "erasure", "cfg"]).agg(["mean", "std"])
    ucsv.columns = [f"{a}_{b}" for a, b in ucsv.columns]
    ucsv.reset_index().to_csv(out / "generated" / "supplement" / "randgallery_utility.csv", index=False,
                              float_format="%.3f")
    for cfg in ("raw", "rp256"):
        for col, nm in (("rank1", "rankone"), ("hnsw_rank1", "hnswrankone")):
            means = [np.mean([ur.loc[(e, s, "none", cfg), col] - uf.loc[(e, s, "none", cfg), col] for s in seeds])
                     for e in encs]
            M.set(f"xbrgvsfirst{CFG_SHORT[cfg]}d{nm}min", signed(min(means)))
            M.set(f"xbrgvsfirst{CFG_SHORT[cfg]}d{nm}max", signed(max(means)))
        for col, nm in (("eer", "eer"), ("tar_fmr01", "tar"), ("hnsw_rank1", "hnswrankone")):
            means = [np.mean([ur.loc[(e, s, "leace_gal", cfg), col] - ur.loc[(e, s, "none", cfg), col] for s in seeds])
                     for e in encs]
            M.set(f"xbrgfit{CFG_SHORT[cfg]}d{nm}min", signed(min(means)))
            M.set(f"xbrgfit{CFG_SHORT[cfg]}d{nm}max", signed(max(means)))


# ----------------------------------------------------------------------------------------------------------------------
# DEF-only quality tertiles (R3-10)
# ----------------------------------------------------------------------------------------------------------------------
def _deftertiles(r, out, M, strict):
    pr = r[r.kind == "dt_probe"].copy()
    encs, seeds = _check_jobs(pr, "deftertiles", strict)
    ag = r[(r.kind == "dt_agreement") & (r.enc == encs[0])].sort_values("seed")
    cols = [f"{k}_{nm}" for nm in ("all", "def", "atk", "tgt") for k in ("n", "share_equal", "kappa")]
    agc = ag[["seed"] + cols].copy()
    agc["cut1_def"], agc["cut2_def"] = zip(*ag["cuts_def"])
    agc["cut1_global"], agc["cut2_global"] = zip(*ag["cuts_global"])
    agc.to_csv(out / "generated" / "supplement" / "deftertiles_agreement.csv", index=False, float_format="%.4f")
    M.add("xbdtagreemin", PCT * ag.share_equal_all.min())
    M.add("xbdtagreemax", PCT * ag.share_equal_all.max())
    M.add("xbdtkappamin", ag.kappa_all.min(), "{:.2f}")
    M.add("xbdtkappamax", ag.kappa_all.max(), "{:.2f}")
    M.set("xbdtagreeevalmin", f"{np.floor(10 * PCT * min(ag.share_equal_atk.min(), ag.share_equal_tgt.min())) / 10:.1f}")
    M.add("xbdtkappaevalmin", min(ag.kappa_atk.min(), ag.kappa_tgt.min()), "{:.2f}")
    dcut = np.abs(np.array(agc[["cut1_def", "cut2_def"]], float) - np.array(agc[["cut1_global", "cut2_global"]], float))
    M.up("xbdtcutdiffmax", float(np.nanmax(dcut)), 1)

    bas = ("lin_ba", "mlp_ba", "knn_ba")
    for col in bas:
        pr[col] = PCT * pr[col]
    keys = ["enc", "seed", "erasure", "cfg"]
    g = pr[pr["labels"] == "global"].set_index(keys)[list(bas)]
    d = pr[pr["labels"] == "deftert"].set_index(keys)[list(bas)]
    diff = (d - g.loc[d.index]).reset_index()
    pd.concat([pr[["labels"] + keys + list(bas)],
               diff.assign(labels="deftert_minus_global")]).to_csv(
        out / "generated" / "supplement" / "deftertiles_probes.csv", index=False, float_format="%.2f")
    per_enc = diff.groupby(["enc", "erasure", "cfg"])[list(bas)].mean()
    M.up("xbdtbachangemax", float(per_enc.abs().to_numpy().max()), 1)
    M.up("xbdtbachangemaxsplit", float(diff[list(bas)].abs().to_numpy().max()), 1)

    lines = []
    eras = (("none", "none"), ("leace", "LEACE (DEF)"), ("leace_db", "LEACE (DB)"))
    for i, (era, elab) in enumerate(eras):
        for kk, (p, lab) in enumerate(PROBES3):
            cells = [elab if kk == 0 else "", lab]
            for cfg in ("raw", "rp256"):
                for labels in ("global", "deftert"):
                    sel = pr[(pr["labels"] == labels) & (pr.erasure == era) & (pr.cfg == cfg)]
                    cells.append(_cell(sel, f"{p}_ba", encs))
                sel = diff[(diff.erasure == era) & (diff.cfg == cfg)]
                m, s = _ms(sel, f"{p}_ba", encs)
                cells.append(_cell_signed(m, s))
            lines.append(" & ".join(cells) + r" \\")
        if i < len(eras) - 1:
            lines.append(r"\addlinespace")
    (out / "generated" / "tab_s_deftertiles_rows.tex").write_text("\n".join(align_pm(lines)) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
# Near-duplicate screen (R3-23)
# ----------------------------------------------------------------------------------------------------------------------
def _dupscreen(r, out, M, strict):
    sm = r[r.kind == "dup_summary"]
    if strict and set(sm.enc) != {FOCUS}:
        raise SystemExit("dupscreen: expected one ctrl-vit job")
    sm = sm.iloc[0]
    sp = r[(r.kind == "dup_split") & (r.enc == sm.enc)].copy()
    if strict and sorted(sp.split.unique()) != list(range(N_SPLITS)):
        raise SystemExit("dupscreen: splits incomplete")
    pd.DataFrame([{k: sm[k] for k in ("enc", "embedding", "n_images", "fmr_target", "n_imp_within", "thr",
                                      "fmr_at_thr", "thr_max", "n_thr_within", "n_thr_across", "n_max_within",
                                      "n_max_across")}]).to_csv(out / "generated" / "supplement" / "dupscreen_summary.csv",
                                                                index=False)
    pd.DataFrame([{"threshold": k, "source_pair": sp_, "pairs": n}
                  for k in ("thr", "max") for sp_, n in sm[f"{k}_by_source_pair"].items()]).to_csv(
        out / "generated" / "supplement" / "dupscreen_source_pairs.csv", index=False)
    sp["by_set_pair"] = sp["by_set_pair"].apply(lambda v: ";".join(f"{k}:{n}" for k, n in sorted(v.items())))
    sp[["split", "threshold", "n_pairs", "n_cross_set", "by_set_pair"]].sort_values(["threshold", "split"]).to_csv(
        out / "generated" / "supplement" / "dupscreen_splits.csv", index=False)
    M.set("xbdupfmr", f"{PCT * sm.fmr_target:g}")
    M.add("xbdupthr", sm.thr, "{:.3f}")
    M.add("xbdupthrmax", sm.thr_max, "{:.3f}")
    M.add("xbdupnimp", int(sm.n_imp_within), "{:,d}")
    for k in ("n_thr_within", "n_thr_across", "n_max_within", "n_max_across"):
        M.add("xbdup" + k.replace("_", ""), int(sm[k]), "{:,d}")
    for thr in ("thr", "max"):
        s_ = sp[sp.threshold == thr]
        M.add(f"xbdup{thr}crossmin", int(s_.n_cross_set.min()), "{:,d}")
        M.add(f"xbdup{thr}crossmax", int(s_.n_cross_set.max()), "{:,d}")
    # exceedances of the first threshold per source against the count expected at the target FMR, with the number
    # of within-source impostor pairs estimated from the image and finger counts (equal images per finger)
    cs_path = Path(STATE.get("results_dir", ".")).parent / "corpus_stats_v5.json"
    if cs_path.exists():
        per = json.loads(cs_path.read_text())["per_source"]
        est = {}
        for src, v in per.items():
            n, f = v["images"], v["fingers"]
            est[src] = n * (n - 1) / 2 - f * (n / f) * (n / f - 1) / 2
        if abs(sum(est.values()) / sm.n_imp_within - 1) > 1e-3:
            raise SystemExit("dupscreen: estimated within-source impostor pairs do not match the screen")
        within = {k.split("|")[0]: n for k, n in sm["thr_by_source_pair"].items() if len(set(k.split("|"))) == 1}
        rows_ = []
        for src in sorted(est, key=lambda t: -within.get(t, 0)):
            n_obs, n_exp = within.get(src, 0), sm.fmr_target * est[src]
            rows_.append({"source": src, "pairs_above_thr": n_obs, "impostor_pairs_est": round(est[src]),
                          "expected": n_exp, "ratio": n_obs / n_exp})
            key = word(src.replace("_", ""))
            M.add(f"xbdupsrc{key}n", n_obs, "{:d}")
            M.add(f"xbdupsrc{key}exp", n_exp, "{:.1f}" if n_exp < 10 else "{:.0f}")
            M.add(f"xbdupsrc{key}ratio", n_obs / n_exp, "{:.2f}" if n_obs / n_exp < 1 else "{:.0f}")
        pd.DataFrame(rows_).to_csv(out / "generated" / "supplement" / "dupscreen_per_source.csv", index=False,
                                   float_format="%.3f")
    atk_tgt = [dict(kv.split(":") for kv in v.split(";") if kv).get("atk-tgt", "0")
               for v in sp[sp.threshold == "thr"].by_set_pair]
    M.add("xbdupatktgtmin", min(int(x) for x in atk_tgt), "{:d}")
    M.add("xbdupatktgtmax", max(int(x) for x in atk_tgt), "{:d}")
    across = {k: n for k, n in sm["max_by_source_pair"].items() if len(set(k.split("|"))) == 2}
    M.set("xbdupmaxsourcepairs", "; ".join(f"{' and '.join(SRC_NAME.get(s, s) for s in k.split('|'))} ({n})"
                                           for k, n in sorted(across.items(), key=lambda t: -t[1])) or "none")
