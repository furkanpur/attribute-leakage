"""Aggregate the grid and INLP JSON lines into LaTeX tables, number macros and figures (runs locally on aggregates).

Usage: python scripts/aggregate.py --grid ../results/grid_v1 --inlp ../results/inlp_v1 --out ../manuscript
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the v5 aggregators import scripts.aggregate

ENC = ["vitb", "vitl", "fingervit", "deepprint", "ctrlvit"]
# figure palette of the article (Okabe-Ito subset, validated for all pairs on a light surface); every figure
# takes its colours from here, and markers are the secondary encoding of the encoder
ENC_COLOR = {"vitb": "#0072B2", "vitl": "#D55E00", "fingervit": "#009E73", "deepprint": "#CC79A7",
             "ctrlvit": "#E69F00"}
ENC_NAME = {"vitb": "ViT-Base", "vitl": "ViT-Large", "fingervit": "finger-vit", "deepprint": "DeepPrint",
            "ctrlvit": "ctrl-vit"}
CFG = ["raw", "rp_full", "rp256", "rp128", "bh512", "bh256", "pca128_rp", "fi128_rp"]
CFG_NAME = {"raw": "Raw", "rp_full": "RP-full", "rp256": "RP-256", "rp128": "RP-128", "bh512": "BH-512",
            "bh256": "BH-256", "pca128_rp": "PCA$_{128}$+RP", "fi128_rp": "FI$_{128}$+RP"}
CFG_PLAIN = {"raw": "Raw", "rp_full": "RP-full", "rp256": "RP-256", "rp128": "RP-128", "bh512": "BH-512",
             "bh256": "BH-256", "pca128_rp": "PCA$_{128}$+RP", "fi128_rp": "FI$_{128}$+RP"}
ATTR = ["src", "dev", "imp", "qual"]
ATTR_NAME = {"src": "SRC", "dev": "DEV", "imp": "IMP", "qual": "QUAL"}
CHANCE = {"src": 1 / 9, "dev": 1 / 10, "imp": 1 / 3, "qual": 1 / 3}
TCRIT = stats.t.ppf(0.975, 4)


def load(path):
    rows = [json.loads(line) for f in sorted(glob.glob(str(Path(path) / "*.jsonl"))) for line in open(f)]
    return pd.DataFrame(rows)


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = TCRIT * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return m, m - h, m + h


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def sci_up(x, sig=2):
    """Upper bound for an 'at most' statement: scientific notation rounded up to `sig` significant digits."""
    import math
    if x <= 0:
        return "$0$"
    e = math.floor(math.log10(x))
    step = 10.0 ** (e - sig + 1)
    m = math.ceil(round(x / step, 9)) * step
    e = math.floor(math.log10(m))
    return f"${m / 10.0 ** e:.{sig - 1}f}\\times10^{{{e}}}$"


def signed(x, nd=2):
    if round(x, nd) == 0:  # no minus sign on a value that rounds to zero
        x = 0.0
    return f"$-${abs(x):.{nd}f}" if x < 0 else f"{x:.{nd}f}"


class Macros:
    def __init__(self):
        self.d = {}

    def add(self, name, value, fmt="{:.1f}"):
        key = "".join(ch for ch in name if ch.isalpha())
        if key in self.d:
            raise KeyError(f"duplicate macro {key} ({name})")
        self.d[key] = fmt.format(value)

    def set(self, name, text):
        key = "".join(ch for ch in name if ch.isalpha())
        if key in self.d:
            raise KeyError(f"duplicate macro {key} ({name})")
        self.d[key] = text

    def up(self, name, value, nd=1):
        """A maximum quoted as an 'at most' bound: rounded up, never down, to `nd` decimals."""
        import math
        f = 10 ** nd
        self.set(name, f"{math.ceil(round(value * f, 9)) / f:.{nd}f}")

    def tex(self):
        return "".join(f"\\newcommand{{\\R{k}}}{{{v}}}\n" for k, v in sorted(self.d.items()))


def word(s):
    """Digits to letters so that macro names stay alphabetic."""
    m = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
         "8": "eight", "9": "nine"}
    return "".join(m.get(ch, ch) for ch in s)


def fmt_ms(m, s, nd=1):
    return f"{m:.{nd}f}"


# Tables list the control encoder (the only one with a low EER on the corpus) first; macros and figures use ENC.
ENC_ORDER = ("ctrlvit", "deepprint", "vitb", "vitl", "fingervit")
# Encoders whose erasure table appears in the main text (all five are in the supplement).
FOCUS_ENC = ("ctrlvit",)
PROBES = (("lin_ba", "Linear"), ("mlp_ba", "MLP"), ("knn_ba", "$k$-NN"))


def fmt_msd(m, s, nd=1):
    """Mean with its standard deviation over splits, as a compact table cell."""
    return f"{m:.{nd}f}\\,{{\\scriptsize$\\pm${s:.{nd}f}}}"


SUBJECT_SOURCES = ("casia_v5", "casia_ageing", "sd301", "sd302", "crossmatch", "uareu")   # subject key = person
FINGER_SOURCES = ("fvc2000", "fvc2002", "polyu_cross")   # subject key does not identify persons: unit = finger
SET_NAME = {"def": "DEF", "atk": "ATK", "tgt": "TGT", "gal": "Gallery", "qry": "Queries"}
SRC_NAME = {"casia_v5": "CASIA-FingerprintV5", "polyu_cross": "PolyU (contact part)", "sd302": "NIST SD302",
            "sd301": "NIST SD301", "casia_ageing": "CASIA-Subject-Ageing", "uareu": "U.are.U sample set",
            "crossmatch": "CrossMatch sample set", "fvc2002": "FVC2002 set B", "fvc2000": "FVC2000 set B"}


def person_counts(stats: dict) -> tuple[int, int, int]:
    """(persons in the sources whose subject keys identify persons, fingers of the other sources, all units)."""
    ps = stats["per_source"]
    persons = sum(ps[s]["groups"] for s in SUBJECT_SOURCES)
    fingers = sum(ps[s]["groups"] for s in FINGER_SOURCES)
    if any(ps[s]["groups"] != ps[s]["fingers"] for s in FINGER_SOURCES):
        raise SystemExit("finger-partitioned source whose units are not fingers")
    return persons, fingers, sum(v["groups"] for v in ps.values())


def _classes(cell: str) -> dict:
    return {k: int(v) for k, v in (kv.rsplit(":", 1) for kv in str(cell).split(";") if kv)}


def def_support(da: pd.DataFrame, stats: dict, part: pd.DataFrame) -> pd.DataFrame:
    """Development-set rows of the attribute support: corpus total minus ATK minus TGT, per split and attribute.

    DEF, ATK and TGT partition the images, and every finger lies in one set, so images, fingers and per-class image
    counts subtract exactly; the source rows are checked against the per-source DEF counts of the partition table.
    """
    rows = []
    for seed in sorted(da.seed.unique()):
        for a in ATTR:
            atk = da[(da.seed == seed) & (da.set == "atk") & (da.attr == a)].iloc[0]
            tgt = da[(da.seed == seed) & (da.set == "tgt") & (da.attr == a)].iloc[0]
            ca, ct = _classes(atk.classes), _classes(tgt.classes)
            cd = {k: n - ca.get(k, 0) - ct.get(k, 0) for k, n in stats[a]["classes"].items()}
            img = stats[a]["images"] - int(atk.images) - int(tgt.images)
            fng = stats[a]["fingers"] - int(atk.fingers) - int(tgt.fingers)
            if min(cd.values()) < 0 or img != sum(cd.values()) or fng <= 0:
                raise SystemExit(f"DEF support of {a} in split {seed} is inconsistent")
            if a == "src":
                ref = part[(part.seed == seed) & (part.set == "def")].set_index("source").images
                if any(int(ref.get(k, 0)) != n for k, n in cd.items()):
                    raise SystemExit(f"DEF source counts of split {seed} differ from the partition table")
            rows.append({"seed": seed, "set": "def", "attr": a, "images": img, "fingers": fng,
                         "n_classes": sum(n > 0 for n in cd.values()),
                         "classes": ";".join(f"{k}:{n}" for k, n in cd.items())})
    return pd.DataFrame(rows)


def partition_summary(df: pd.DataFrame, by=("set",)) -> pd.DataFrame:
    """Per group: (mean, min, max) over splits of the totals of units, fingers and images."""
    tot = df.groupby(["seed", *by])[["units", "fingers", "images"]].sum().reset_index()
    out = {}
    for key, g in tot.groupby(list(by)):
        out[key[0] if len(by) == 1 else key] = {c: (float(g[c].mean()), int(g[c].min()), int(g[c].max()))
                                               for c in ("units", "fingers", "images")}
    return pd.DataFrame(out).T


def fmt_range(t) -> str:
    m, lo, hi = t
    return f"{m:,.0f} [{lo:,}--{hi:,}]" if lo != hi else f"{lo:,}"


def fmt_range_cols(t) -> str:
    """fmt_range as two table cells, the mean (right-aligned column) and the range (left-aligned column), so that
    the means line up whether or not a range follows."""
    m, lo, hi = t
    return f"{m:,.0f} & [{lo:,}--{hi:,}]" if lo != hi else f"{lo:,} & "


def write_partition(out: Path, stats_path: str, M) -> None:
    """Main-text partition table, supplementary support tables and the person-count macros."""
    persons, fp_fingers, units = person_counts(json.loads(Path(stats_path).read_text()))
    M.add("persons", persons, "{:,d}")
    M.add("fpfingers", fp_fingers, "{:,d}")
    M.add("units", units, "{:,d}")
    sup = out / "generated" / "supplement"
    df = pd.read_csv(sup / "support_per_split.csv")
    s = partition_summary(df[df.set.isin(["def", "atk", "tgt"])])
    lines = [" & ".join([SET_NAME[k]] + [fmt_range(s.loc[k, c]) for c in ("units", "fingers", "images")]) + r" \\"
             for k in ("def", "atk", "tgt")]
    (out / "generated" / "tab_partition_rows.tex").write_text("\n".join(lines) + "\n")
    s2 = partition_summary(df, by=("set", "source"))
    lines = []
    for i, st in enumerate(("def", "atk", "tgt", "gal", "qry")):
        for k, src in enumerate(SRC_NAME):
            cells = [SET_NAME[st] if k == 0 else "", SRC_NAME[src], fmt_range(s2.loc[(st, src), "units"])]
            cells += [fmt_range_cols(s2.loc[(st, src), c]) for c in ("fingers", "images")]
            lines.append(" & ".join(cells) + r" \\")
        if i < 4:
            lines.append(r"\addlinespace")
    (sup / "sup_partition_rows.tex").write_text("\n".join(lines) + "\n")
    da = pd.read_csv(sup / "support_by_attribute_per_split.csv")
    da = pd.concat([def_support(da, json.loads(Path(stats_path).read_text()), df), da], ignore_index=True)
    lines = []
    for i, st in enumerate(("def", "atk", "tgt", "gal", "qry")):
        for k, a in enumerate(ATTR):
            g = da[(da.set == st) & (da.attr == a)]
            cells = [SET_NAME[st] if k == 0 else "", ATTR_NAME[a]]
            for c in ("images", "fingers", "n_classes"):
                fmt = fmt_range if c == "n_classes" else fmt_range_cols
                cells.append(fmt((float(g[c].mean()), int(g[c].min()), int(g[c].max()))))
            lines.append(" & ".join(cells) + r" \\")
        if i < 4:
            lines.append(r"\addlinespace")
    (sup / "sup_attrsupport_rows.tex").write_text("\n".join(lines) + "\n")


def enc_mean_sd(frame, era, cfg, attr, col, encs):
    """Mean over splits of the per-split mean over encoders, and its standard deviation over splits."""
    sel = frame[(frame.erasure == era) & (frame.cfg == cfg) & (frame.attr == attr) & frame.enc.isin(encs)]
    per_split = sel.groupby("seed")[col].mean()
    if sel.groupby("seed").enc.nunique().min() != len(encs):
        raise SystemExit(f"incomplete encoder set for {era}/{cfg}/{attr}/{col}")
    return per_split.mean(), per_split.std()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--inlp", default=None)
    ap.add_argument("--budget", default=None)
    ap.add_argument("--format", default=None)
    ap.add_argument("--revision", default=None, help="results of run_revision.py")
    ap.add_argument("--revision2", default=None, help="results of run_revision2.py")
    ap.add_argument("--geo", default=None, help="image-format control (extract_geo.py, run_grid.py on its encoders)")
    ap.add_argument("--mlp-grouped", default=None, help="run_mlp_grouped.py: MLP with grouped early stopping")
    ap.add_argument("--corpus-stats", default=None, help="results/corpus_stats.json (persons, partition table)")
    ap.add_argument("--nfiq", default=None, help="v5: results/nfiq2_v230 (nfiq2_summary.json)")
    ap.add_argument("--dp", default=None, help="v5: DeepPrint variant selection (dp_selection.json)")
    ap.add_argument("--geo2", default=None, help="v5: extract_geo2.py summaries (orig checks, GPU timing, sizes)")
    ap.add_argument("--c2a", default=None, help="v5: run_imbalance_hyper.py results")
    ap.add_argument("--c2b", default=None, help="v5: run_extra2.py results")
    ap.add_argument("--c2b-partial", action="store_true", help="aggregate incomplete run_extra2.py results")
    ap.add_argument("--ablation", action="store_true",
                    help="v5: ablation summary (aggregate_ablation.py) from --grid, --geo, --c2a, --c2b, --dporig and "
                         "--grid-old")
    ap.add_argument("--dporig", default=None,
                    help="v5: run_grid.py on the first DeepPrint chain (encoder deepprintorig)")
    ap.add_argument("--grid-old", default=None, help="v5: grid with the earlier NFIQ 2 labels (QUAL comparison)")
    ap.add_argument("--r2", default=None,
                    help="round 2: results of r2_extra.py (fitsize, dupsens, inlpbal), run_grid.py and "
                         "run_mlp_grouped.py on dinov2b, and dinov2b_summary.json (aggregate_r2.py)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "generated").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    g = load(args.grid)
    M = Macros()
    att = g[g.kind == "attack"].copy()
    for col in ("lin_ba", "mlp_ba", "knn_ba"):
        att[col] = 100 * att[col]
    mlpg = None
    if args.mlp_grouped:
        # the MLP of every cell is the grouped-early-stopping probe; the grid's original values are kept for the
        # comparison in the robustness section
        mlpg = load(args.mlp_grouped)
        mlpg = mlpg[mlpg.kind == "mlp_grouped"].set_index(["enc", "seed", "erasure", "cfg", "attr"])["ba"] * 100
        if mlpg.index.duplicated().any():
            raise SystemExit("duplicate grouped-MLP cells")
        key = list(zip(att.enc, att.seed, att.erasure, att.cfg, att.attr))
        missing = [k for k in key if k not in mlpg.index]
        if missing:
            raise SystemExit(f"grouped MLP missing for {len(missing)} grid cells, e.g. {missing[:3]}")
        att["mlp_ba_orig"] = att["mlp_ba"]
        att["mlp_ba"] = mlpg.loc[key].to_numpy()
        att = att.rename(columns={"mlp_f1": "mlp_f1_orig"})   # macro-F1 of the built-in split; grouped runs give BA
    att["best_ba"] = att[["lin_ba", "mlp_ba", "knn_ba"]].max(axis=1)
    uti = g[g.kind == "utility"].copy()
    for col in ("eer", "tar_fmr1", "tar_fmr01", "rank1", "rank10", "hnsw_rank1", "hnsw_recall10"):
        uti[col] = 100 * uti[col]
    nseeds = att.seed.nunique()
    M.add("nseeds", nseeds, "{:d}")
    num_a = [c for c in att.select_dtypes("number").columns if c not in ("seed", "split_seed", "key_seed")]
    num_u = [c for c in uti.select_dtypes("number").columns if c not in ("seed", "split_seed", "key_seed")]
    agg = att.groupby(["enc", "erasure", "cfg", "attr"])[num_a].agg(["mean", "std"])
    # "best probe" = the best of the three probe means (not the per-split maximum, which is optimistically biased)
    agg[("best_ba", "mean")] = agg[[("lin_ba", "mean"), ("mlp_ba", "mean"), ("knn_ba", "mean")]].max(axis=1)
    # its spread is that of the probe with the highest mean (not of a per-split maximum)
    _win = np.argmax(agg[[("lin_ba", "mean"), ("mlp_ba", "mean"), ("knn_ba", "mean")]].to_numpy(), axis=1)
    agg[("best_ba", "std")] = agg[[("lin_ba", "std"), ("mlp_ba", "std"), ("knn_ba", "std")]].to_numpy()[
        np.arange(len(_win)), _win]
    uagg = uti.groupby(["enc", "erasure", "cfg"])[num_u].agg(["mean", "std"])

    def A(enc, era, cfg, attr, col):
        return agg.loc[(enc, era, cfg, attr), (col, "mean")]

    def U(enc, era, cfg, col):
        return uagg.loc[(enc, era, cfg), (col, "mean")]

    # ---------------- Table: raw leakage (rows: attribute x attacker; columns: encoders; mean +- SD) ----------------
    def cell(e, era, cfg, a, col, nd=1):
        return fmt_msd(agg.loc[(e, era, cfg, a), (col, "mean")], agg.loc[(e, era, cfg, a), (col, "std")], nd)

    lines = []
    for i, a in enumerate(ATTR):
        rows = [(f"A1 {lab}", col, 1) for col, lab in PROBES]
        rows.append(("A1 ridge $R^2$", "r2", 2) if a == "qual" else ("A0 NMI", "clu_nmi", 2))
        for k, (lab, col, nd) in enumerate(rows):
            head = f"{ATTR_NAME[a]} ({100 * CHANCE[a]:.1f})" if k == 0 else ""
            lines.append(" & ".join([head, lab] + [cell(e, "none", "raw", a, col, nd) for e in ENC_ORDER]) + r" \\")
        if i < len(ATTR) - 1:
            lines.append(r"\addlinespace")
    (out / "generated" / "tab_raw_rows.tex").write_text("\n".join(lines) + "\n")
    # macros for raw
    for a in ATTR:
        for col, nm in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp"), ("best_ba", "best")):
            vals = [A(e, "none", "raw", a, col) for e in ENC]
            M.add(f"raw{a}{nm}min", min(vals)); M.add(f"raw{a}{nm}max", max(vals))
        nm = [agg.loc[(e, "none", "raw", a), ("clu_nmi", "mean")] for e in ENC]
        M.add(f"raw{a}nmimin", min(nm), "{:.2f}"); M.add(f"raw{a}nmimax", max(nm), "{:.2f}")
        M.up(f"raw{a}nmibound", max(nm), 3)
        for e in ENC:
            for col, nm2 in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp"), ("best_ba", "best")):
                M.add(f"raw{a}{e}{nm2}", A(e, "none", "raw", a, col))
            M.add(f"raw{a}{e}nmi", agg.loc[(e, "none", "raw", a), ("clu_nmi", "mean")], "{:.2f}")
            M.add(f"raw{a}{e}nmifine", agg.loc[(e, "none", "raw", a), ("clu_nmi", "mean")], "{:.3f}")
            M.add(f"raw{a}{e}ari", agg.loc[(e, "none", "raw", a), ("clu_ari", "mean")], "{:.2f}")
    for a in ATTR:
        ar = [agg.loc[(e, "none", "raw", a), ("clu_ari", "mean")] for e in ENC]
        M.add(f"raw{a}arimax", max(ar), "{:.2f}")
    sizes = g[g.kind == "attack"].drop_duplicates(["seed"])[["n_def", "n_atk", "n_tgt"]]
    for col, nm in (("n_def", "ndef"), ("n_atk", "natk"), ("n_tgt", "ntgt")):
        M.add(f"{nm}min", int(sizes[col].min()), "{:,d}")
        M.add(f"{nm}max", int(sizes[col].max()), "{:,d}")
    r2 = [agg.loc[(e, "none", "raw", "qual"), ("r2", "mean")] for e in ENC]
    M.add("rawrtwomin", min(r2), "{:.2f}"); M.add("rawrtwomax", max(r2), "{:.2f}")

    # ---------------- invariance check (raw vs rp_full) ----------------
    a0 = att[(att.erasure == "none")].set_index(["enc", "seed", "attr", "cfg"])
    diffs = {}
    for col in ("lin_ba", "knn_ba", "clu_nmi", "mlp_ba"):
        d = []
        for e in ENC:
            for s in range(nseeds):
                for a in ATTR:
                    d.append(abs(a0.loc[(e, s, a, "raw"), col] - a0.loc[(e, s, a, "rp_full"), col]))
        diffs[col] = max(d)
    M.up("invlin", diffs["lin_ba"], 2)
    M.add("invknn", diffs["knn_ba"], "{:.2f}")
    M.add("invnmi", diffs["clu_nmi"], "{:.3f}")
    M.up("invmlp", diffs["mlp_ba"], 1)

    # ---------------- protection survival: retained chance-normalised leakage ----------------
    def L(ba, a):
        c = 100 * CHANCE[a]
        return (ba - c) / (100 - c)

    ret = {}
    for cfg in CFG:
        for probe in ("lin_ba", "knn_ba", "best_ba"):
            r = []
            for e in ENC:
                for a in ATTR:
                    r.append(L(A(e, "none", cfg, a, probe), a) / L(A(e, "none", "raw", a, probe), a))
            ret[(cfg, probe)] = r
            M.add(f"ret{word(cfg)}{probe}min", 100 * min(r), "{:.0f}")
            M.add(f"ret{word(cfg)}{probe}mean", 100 * np.mean(r), "{:.0f}")
            if cfg in ("rp256", "bh512") and probe == "knn_ba":   # per encoder, mean over the four attributes
                for e in ENC:
                    M.add(f"ret{word(cfg)}{probe}{e}", 100 * np.mean([L(A(e, "none", cfg, a, probe), a)
                                                                    / L(A(e, "none", "raw", a, probe), a)
                                                                    for a in ATTR]), "{:.0f}")
    # H2 per probe (Section 7.1): cells (encoder x attribute x reduced configuration) in which a probe keeps less
    # than half of its raw leakage L, and the range of the retained share over those cells
    for probe, nm in (("lin_ba", "lin"), ("mlp_ba", "mlp"), ("knn_ba", "knn")):
        below, cells = [], 0
        for cfg in ("rp256", "rp128", "bh512", "bh256"):
            for e in ENC:
                for a in ATTR:
                    cells += 1
                    r = L(A(e, "none", cfg, a, probe), a) / L(A(e, "none", "raw", a, probe), a)
                    if r < 0.5:
                        below.append((e, a, cfg, r))
        M.add(f"retbelowhalf{nm}n", len(below), "{:d}")
        if nm == "lin":
            M.add("retbelowhalfcells", cells, "{:d}")
        if below:
            M.add(f"retbelowhalf{nm}min", 100 * min(b[3] for b in below), "{:.0f}")
            M.add(f"retbelowhalf{nm}max", 100 * max(b[3] for b in below), "{:.0f}")
            M.set(f"retbelowhalf{nm}enc", ",".join(sorted({b[0] for b in below})))
    # H2 for A0 (Section 7.1): encoder x reduced-configuration cells per attribute in which the NMI keeps at least
    # half of its raw value; ctrl-vit's device code and impression type are left out (near-random raw clusters)
    for a in ATTR:
        n_ok, n_all, miss = 0, 0, []
        for cfg in ("rp256", "rp128", "bh512", "bh256"):
            for e in ENC:
                if e == "ctrlvit" and a in ("dev", "imp"):
                    continue
                n_all += 1
                r = agg.loc[(e, "none", cfg, a), ("clu_nmi", "mean")] / agg.loc[(e, "none", "raw", a), ("clu_nmi", "mean")]
                n_ok += r >= 0.5
                if r < 0.5:
                    miss.append(r)
        M.add(f"hzeronmi{a}ok", int(n_ok), "{:d}")
        M.add(f"hzeronmi{a}cells", n_all, "{:d}")
        if miss:
            M.add(f"hzeronmi{a}missmin", 100 * min(miss), "{:.0f}")
            M.add(f"hzeronmi{a}missmax", 100 * max(miss), "{:.0f}")
    for cfg in CFG:
        for a in ATTR:
            vals = [A(e, "none", cfg, a, "best_ba") for e in ENC]
            M.add(f"prot{word(cfg)}{a}bestmin", min(vals)); M.add(f"prot{word(cfg)}{a}bestmax", max(vals))
            for probe, nm in (("lin_ba", "lin"), ("knn_ba", "knn")):
                vals = [A(e, "none", cfg, a, probe) for e in ENC]
                M.add(f"prot{word(cfg)}{a}{nm}min", min(vals)); M.add(f"prot{word(cfg)}{a}{nm}max", max(vals))
            nm = [agg.loc[(e, "none", cfg, a), ("clu_nmi", "mean")] for e in ENC]
            M.add(f"prot{word(cfg)}{a}nmimax", max(nm), "{:.2f}")
    # encoder means per configuration (for the text)
    for cfg in CFG:
        for a in ATTR:
            for probe, nm in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp"), ("best_ba", "best")):
                M.add(f"mean{word(cfg)}{a}{nm}", np.mean([A(e, "none", cfg, a, probe) for e in ENC]))
            for e in ENC:
                for probe, nm in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp")):
                    M.add(f"cell{word(cfg)}{a}{e}{nm}", A(e, "none", cfg, a, probe))
    # key dispersion
    kd = g[g.kind == "keydisp"]
    if len(kd):
        sds = []
        for (e, cfg, a), grp in kd.groupby(["enc", "cfg", "attr"]):
            sds += [100 * grp.lin_ba.std(ddof=1), 100 * grp.knn_ba.std(ddof=1)]
        M.up("keysdmax", max(sds), 1)
        # spread across splits for comparison
        sp = []
        for e in ENC:
            for cfg in ("rp256", "bh512"):
                for a in ("src", "dev"):
                    sp += [agg.loc[(e, "none", cfg, a), ("lin_ba", "std")], agg.loc[(e, "none", cfg, a), ("knn_ba", "std")]]
        M.add("splitsdmax", max(sp), "{:.1f}")
        # how often the key spread (first split) is below the split spread of the same cell
        kcmp = []
        for (e, cfg, a), grp in kd.groupby(["enc", "cfg", "attr"]):
            for col in ("lin_ba", "knn_ba"):
                kcmp.append(bool(100 * grp[col].std(ddof=1) < agg.loc[(e, "none", cfg, a), (col, "std")]))
        M.add("keysmaller", int(sum(kcmp)), "{:d}")
        M.add("keycomparisons", len(kcmp), "{:d}")

    # ---------------- figure: protection survival ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                         "legend.fontsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "pdf.fonttype": 42,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333",
                         "ytick.color": "#333333", "axes.labelcolor": "#111111"})
    colors = ENC_COLOR
    markers = {"vitb": "o", "vitl": "s", "fingervit": "^", "deepprint": "D", "ctrlvit": "v"}
    style = dict(lw=1.4, ms=5.5, mec="white", mew=0.7)
    ylims = {"src": (0, 90), "dev": (0, 90), "imp": (25, 100), "qual": (25, 80)}
    xlab = ["Raw", "RP\nfull", "RP\n256", "RP\n128", "BH\n512", "BH\n256", "PCA$_{128}$\n+RP", "FI$_{128}$\n+RP"]
    fig, axes = plt.subplots(4, 2, figsize=(7.13, 6.9), sharex=True, sharey="row")
    xs = np.arange(len(CFG))
    for i, a in enumerate(ATTR):
        for j, (probe, lab) in enumerate((("lin_ba", "Linear probe"), ("knn_ba", "$k$-NN probe"))):
            ax = axes[i, j]
            ax.axhline(100 * CHANCE[a], color="#777777", lw=0.9, ls=(0, (4, 3)), zorder=1)
            for e in ENC:
                ys = [A(e, "none", cfg, a, probe) for cfg in CFG]
                ax.plot(xs, ys, marker=markers[e], color=colors[e], label=ENC_NAME[e], zorder=3, **style)
            ax.set_ylim(*ylims[a])
            ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(lab, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{ATTR_NAME[a]}\nbalanced acc. (%)")
            if j == 1:
                # below the chance line, where no marker lies (every value of the figure is above chance)
                ax.annotate("chance", xy=(len(CFG) - 0.6, 100 * CHANCE[a]), xytext=(0, -1.5),
                            textcoords="offset points", ha="right", va="top", fontsize=8, color="#555555",
                            annotation_clip=False)
        axes[i, 0].set_xticks(xs)
    for ax in axes[-1]:
        ax.set_xticks(xs)
        ax.set_xticklabels(xlab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=0.8)
    fig.savefig(out / "figures" / "fig2_protection.pdf")
    plt.close(fig)

    # ---------------- Table: erasure (RP-256), focus encoders in the main text, all encoders in the supplement --------
    states = [("none", "none"), ("leace", "LEACE (DEF)"), ("leace_db", "LEACE (DB)")]
    util_rows = [("eer", "EER", 2), ("tar_fmr01", "TMR", 1), ("hnsw_rank1", "Rank-1", 1)]  # defined in the caption
    short = {"none": "none", "leace": "DEF", "leace_db": "DB"}     # main-table headers; the caption names the fits

    def ucell(e, era, cfg, col, nd):
        return fmt_msd(uagg.loc[(e, era, cfg), (col, "mean")], uagg.loc[(e, era, cfg), (col, "std")], nd)

    ncol = 2 + len(states) * len(FOCUS_ENC)
    body = [r"\begin{tabular}{@{}ll" + "r" * (ncol - 2) + "@{}}", r"\toprule"]
    if len(FOCUS_ENC) > 1:
        body.append(" & & " + " & ".join(rf"\multicolumn{{{len(states)}}}{{c}}{{{ENC_NAME[e]}}}" for e in FOCUS_ENC)
                    + r" \\")
    if len(FOCUS_ENC) == 1:
        body.append(r" & & & \multicolumn{2}{c}{LEACE fit} \\")
        body.append(r"\cmidrule(l){4-5}")
    body.append("Attribute & Attacker & " + " & ".join(short[era] for _ in FOCUS_ENC for era, _ in states) + r" \\")
    body.append(r"\midrule")
    for a in ATTR:
        for k, (col, lab) in enumerate(PROBES):
            head = f"{ATTR_NAME[a]} ({100 * CHANCE[a]:.1f})" if k == 0 else ""
            body.append(" & ".join([head, lab] + [cell(e, era, "rp256", a, col) for e in FOCUS_ENC
                                                  for era, _ in states]) + r" \\")
        body.append(r"\addlinespace")
    for k, (col, lab, nd) in enumerate(util_rows):
        body.append(" & ".join(["Utility" if k == 0 else "", lab] + [ucell(e, era, "rp256", col, nd)
                                                                       for e in FOCUS_ENC for era, _ in states])
                    + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (out / "generated" / "tab_erasure_rows.tex").write_text("\n".join(body) + "\n")
    sup = out / "generated" / "supplement"
    sup.mkdir(parents=True, exist_ok=True)
    for a in ATTR:   # one supplementary table per attribute: rows encoder x eraser, columns the three probes
        lines = []
        for i, e in enumerate(ENC_ORDER):
            for k, (era, lab) in enumerate(states):
                lines.append(" & ".join([ENC_NAME[e] if k == 0 else "", lab]
                                        + [cell(e, era, "rp256", a, col) for col, _ in PROBES]
                                        + [cell(e, era, "rp256", a, "clu_nmi", 2)]
                                        + [signed(agg.loc[(e, era, "rp256", a), ("clu_ari", "mean")]) + r"\,{\scriptsize$\pm$"
                                           + f"{agg.loc[(e, era, 'rp256', a), ('clu_ari', 'std')]:.2f}" + "}"])
                             + r" \\")
            if i < len(ENC_ORDER) - 1:
                lines.append(r"\addlinespace")
        (sup / f"sup_erasure_{a}_rows.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for i, e in enumerate(ENC_ORDER):
        for k, (era, lab) in enumerate(states):
            lines.append(" & ".join([ENC_NAME[e] if k == 0 else "", lab]
                                    + [ucell(e, era, "rp256", col, nd) for col, _, nd in util_rows]) + r" \\")
        if i < len(ENC_ORDER) - 1:
            lines.append(r"\addlinespace")
    (sup / "sup_erasure_utility_rows.tex").write_text("\n".join(lines) + "\n")
    # split SDs of the raw verification and identification figures of the encoder table (means only there)
    M.up("rawsdeermax", max(uagg.loc[(e, "none", "raw"), ("eer", "std")] for e in ENC), 2)
    M.up("rawsdrankonemax", max(uagg.loc[(e, "none", "raw"), ("rank1", "std")] for e in ENC), 1)
    # ctrl-vit's utility after joint LEACE for every template configuration (the utility rule of Section 7.1)
    lines = []
    for i, cfg in enumerate(CFG):
        for k, (era, lab) in enumerate(states):
            lines.append(" & ".join([CFG_NAME[cfg] if k == 0 else "", lab]
                                    + [ucell("ctrlvit", era, cfg, col, nd) for col, _, nd in util_rows]) + r" \\")
        if i < len(CFG) - 1:
            lines.append(r"\addlinespace")
    (sup / "sup_erasure_utility_ctrlvit_rows.tex").write_text("\n".join(lines) + "\n")
    for a in ATTR:   # all eight template configurations without erasure (the values behind the protection figure)
        lines = []
        for i, e in enumerate(ENC_ORDER):
            for k, cfg in enumerate(CFG):
                # A0's NMI for every attribute; for QUAL also the R^2 of A1's ridge regression of the NFIQ 2 score
                extra = [cell(e, "none", cfg, a, "clu_nmi", 2)] + ([cell(e, "none", cfg, a, "r2", 2)] if a == "qual" else [])
                lines.append(" & ".join([ENC_NAME[e] if k == 0 else "", CFG_NAME[cfg]]
                                        + [cell(e, "none", cfg, a, col) for col, _ in PROBES] + extra) + r" \\")
            if i < len(ENC_ORDER) - 1:
                lines.append(r"\addlinespace")
        (sup / f"sup_protection_{a}_rows.tex").write_text("\n".join(lines) + "\n")

    # ---------------- erasure macros: residual leakage and paired utility changes ----------------
    oth_eer = []        # paired RP-256 EER changes (points) of the encoders other than ctrl-vit, DEF and DB fits
    for era in ("leace", "leace_db"):
        for cfg in ("raw", "rp256", "bh512", "fi128_rp", "pca128_rp", "rp128", "bh256", "rp_full"):
            for a in ATTR:
                for probe, nm in (("lin_ba", "lin"), ("mlp_ba", "mlp"), ("knn_ba", "knn"), ("best_ba", "best")):
                    vals = [A(e, era, cfg, a, probe) for e in ENC]
                    M.add(f"er{word(era)}{word(cfg)}{a}{nm}min", min(vals))
                    M.add(f"er{word(era)}{word(cfg)}{a}{nm}max", max(vals))
                nmv = [agg.loc[(e, era, cfg, a), ("clu_nmi", "mean")] for e in ENC]
                M.add(f"er{word(era)}{word(cfg)}{a}nmimax", max(nmv), "{:.2f}")
            # chance-normalised reduction of linear and kNN leakage relative to the unerased pipeline
            for probe, nm in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp")):
                red = []
                for e in ENC:
                    for a in ATTR:
                        l0 = L(A(e, "none", cfg, a, probe), a)
                        l1 = L(A(e, era, cfg, a, probe), a)
                        red.append(100 * (1 - l1 / l0))
                M.add(f"red{word(era)}{word(cfg)}{nm}mean", np.mean(red), "{:.0f}")
                M.add(f"keep{word(era)}{word(cfg)}{nm}mean", 100 - np.mean(red), "{:.0f}")
                M.add(f"red{word(era)}{word(cfg)}{nm}min", min(red), "{:.0f}")
                M.add(f"red{word(era)}{word(cfg)}{nm}max", max(red), "{:.0f}")
            if cfg == "rp256":
                # per encoder and attribute: share of each probe's chance-normalised leakage kept after erasure
                for e in ENC:
                    for a2 in ATTR:
                        for probe, nm in (("lin_ba", "lin"), ("mlp_ba", "mlp"), ("knn_ba", "knn")):
                            M.add(f"keep{word(era)}{word(cfg)}{nm}{e}{a2}",
                                  100 * L(A(e, era, cfg, a2, probe), a2) / L(A(e, "none", cfg, a2, probe), a2), "{:.0f}")
                # per encoder: share of the k-NN probe's chance-normalised leakage that remains after erasure
                for e in ENC:
                    keep = [L(A(e, era, cfg, a2, "knn_ba"), a2) / L(A(e, "none", cfg, a2, "knn_ba"), a2) for a2 in ATTR]
                    M.add(f"knnkeep{word(era)}{e}min", 100 * min(keep), "{:.0f}")
                    M.add(f"knnkeep{word(era)}{e}max", 100 * max(keep), "{:.0f}")
            # paired utility change
            u = uti.set_index(["enc", "erasure", "cfg", "seed"])
            for col, nm, nd in (("eer", "eer", "{:.2f}"), ("tar_fmr01", "tar", "{:.2f}"), ("rank1", "rankone", "{:.2f}"),
                                ("hnsw_rank1", "hnswrankone", "{:.2f}"), ("hnsw_recall10", "recall", "{:.2f}")):
                lo_all, hi_all, means = [], [], []
                for e in ENC:
                    dlt = [u.loc[(e, era, cfg, s), col] - u.loc[(e, "none", cfg, s), col] for s in range(nseeds)]
                    m, lo, hi = float(np.mean(dlt)), float(np.min(dlt)), float(np.max(dlt))  # range over splits
                    means.append(m); lo_all.append(lo); hi_all.append(hi)
                    M.set(f"d{word(era)}{word(cfg)}{nm}{e}", signed(m))
                    M.set(f"d{word(era)}{word(cfg)}{nm}{e}lo", signed(lo))
                    M.set(f"d{word(era)}{word(cfg)}{nm}{e}hi", signed(hi))
                    # relative change: mean paired change over the mean of the unerased split values, in per cent
                    base = float(np.mean([u.loc[(e, "none", cfg, s), col] for s in range(nseeds)]))
                    M.set(f"rel{word(era)}{word(cfg)}{nm}{e}", signed(100 * m / base, 0))
                M.set(f"d{word(era)}{word(cfg)}{nm}min", signed(min(means)))
                M.set(f"d{word(era)}{word(cfg)}{nm}max", signed(max(means)))
                if nm == "eer" and cfg == "rp256":
                    oth_eer += [mm for e, mm in zip(ENC, means) if e != "ctrlvit"]
    if oth_eer:
        M.set("deerothersmin", signed(min(oth_eer)))
        M.set("deerothersmax", signed(max(oth_eer)))
    # per-encoder erasure cells (raw and rp256) and encoder means
    for era in ("leace", "leace_db"):
        for cfg in ("raw", "rp256", "bh512", "fi128_rp"):
            for a in ATTR:
                for probe, nm in (("lin_ba", "lin"), ("knn_ba", "knn"), ("mlp_ba", "mlp")):
                    M.add(f"ermean{word(era)}{word(cfg)}{a}{nm}", np.mean([A(e, era, cfg, a, probe) for e in ENC]))
                    for e in ENC:
                        M.add(f"ercell{word(era)}{word(cfg)}{a}{e}{nm}", A(e, era, cfg, a, probe))
    # attacker A0 after erasure (RP-256): per-encoder NMI and ARI, and the relative loss of NMI over the encoders
    for a in ATTR:
        for e in ENC:
            M.add(f"cellrptwofivesix{a}{e}nmi", agg.loc[(e, "none", "rp256", a), ("clu_nmi", "mean")], "{:.2f}")
            for era in ("leace", "leace_db"):
                M.add(f"ercell{word(era)}rptwofivesix{a}{e}nmi", agg.loc[(e, era, "rp256", a), ("clu_nmi", "mean")],
                      "{:.2f}")
                M.set(f"ercell{word(era)}rptwofivesix{a}{e}ari", signed(agg.loc[(e, era, "rp256", a), ("clu_ari", "mean")]))
        for era in ("leace", "leace_db"):
            red = [100 * (1 - agg.loc[(e, era, "rp256", a), ("clu_nmi", "mean")]
                          / agg.loc[(e, "none", "rp256", a), ("clu_nmi", "mean")]) for e in ENC]
            M.add(f"nmired{word(era)}{a}min", min(red), "{:.0f}")
            M.add(f"nmired{word(era)}{a}max", max(red), "{:.0f}")
            ar = [agg.loc[(e, era, "rp256", a), ("clu_ari", "mean")] for e in ENC]
            M.set(f"er{word(era)}rptwofivesix{a}arimax", signed(max(ar)))
    # A0 per cell (Section 7.1): cells that keep at least half of their RP-256 NMI after both the DEF and the DB fit,
    # leaving out ctrl-vit's device code and impression type, whose clusters are close to random partitions already
    # before erasure (Section 6.1)
    keep_cells, n_a0 = [], 0
    for a in ATTR:
        for e in ENC:
            if e == "ctrlvit" and a in ("dev", "imp"):
                continue
            n_a0 += 1
            n0 = agg.loc[(e, "none", "rp256", a), ("clu_nmi", "mean")]
            k = [agg.loc[(e, era, "rp256", a), ("clu_nmi", "mean")] / n0 for era in ("leace", "leace_db")]
            if min(k) >= 0.5:
                keep_cells.append((e, a, k))
    M.add("nmikeepcells", n_a0, "{:d}")
    M.add("nmikeephalfn", len(keep_cells), "{:d}")
    M.set("nmikeephalfnword", ("no", "one", "two", "three", "four", "five", "six")[len(keep_cells)]
          if len(keep_cells) < 7 else str(len(keep_cells)))
    if keep_cells:
        M.add("nmikeephalfmin", 100 * min(min(c[2]) for c in keep_cells), "{:.0f}")
        M.add("nmikeephalfmax", 100 * max(max(c[2]) for c in keep_cells), "{:.0f}")
        M.set("nmikeephalfcells", ",".join(f"{e}-{a}" for e, a, _ in keep_cells))
    # H3 per probe (Section 7.1): encoder x attribute cells in which a probe keeps at least half of its RP-256
    # leakage after each fit; the shares below one half, with one decimal
    for era in ("leace", "leace_db"):
        for probe, nm in (("lin_ba", "lin"), ("mlp_ba", "mlp"), ("knn_ba", "knn")):
            sh = {(e, a): L(A(e, era, "rp256", a, probe), a) / L(A(e, "none", "rp256", a, probe), a)
                  for e in ENC for a in ATTR}
            M.add(f"hthree{word(era)}{nm}ok", sum(v >= 0.5 for v in sh.values()), "{:d}")
            M.add(f"hthree{word(era)}{nm}cells", len(sh), "{:d}")
            for (e, a), v in sh.items():
                M.add(f"hthree{word(era)}{nm}{e}{a}", 100 * v, "{:.1f}")
    # H4 by erasure state (Section 7.1): PCA128+RP minus FI128+RP in points, for the encoder mean (mean over the
    # encoders within a split, SD over the splits) and for ctrl-vit (SD over splits); a gap counts when it exceeds
    # the larger of the two standard deviations
    for era in ("none", "leace", "leace_db"):
        for a in ATTR:
            for probe, nm in (("lin_ba", "lin"), ("mlp_ba", "mlp"), ("knn_ba", "knn")):
                sub = att[(att.erasure == era) & (att.attr == a)]
                for who, rows in (("mean", sub), ("ctrlvit", sub[sub.enc == "ctrlvit"])):
                    t = rows.groupby(["seed", "cfg"])[probe].mean().unstack()
                    if not {"pca128_rp", "fi128_rp"} <= set(t.columns):
                        continue
                    gap = float(t["pca128_rp"].mean() - t["fi128_rp"].mean())
                    sd = float(max(t["pca128_rp"].std(ddof=1), t["fi128_rp"].std(ddof=1)))
                    tag = f"hfour{word(era)}{a}{nm}{who}"
                    M.add(f"{tag}pca", float(t["pca128_rp"].mean()))
                    M.add(f"{tag}fi", float(t["fi128_rp"].mean()))
                    M.set(f"{tag}gap", signed(gap, 1))
                    M.add(f"{tag}sd", sd)
                    M.set(f"{tag}diff", "yes" if gap > sd else "no")
    M.add("hnswrecallmin", uti["hnsw_recall10"].min(), "{:.1f}")
    M.up("hnswrankdiffmax", (uti["hnsw_rank1"] - uti["rank1"]).abs().max(), 1)
    sd_ba = []
    for e in ENC:
        for a in ATTR:
            for col in ("lin_ba", "mlp_ba", "knn_ba"):
                sd_ba.append(agg.loc[(e, "none", "raw", a), (col, "std")])
                for era in ("none", "leace", "leace_db"):
                    sd_ba.append(agg.loc[(e, era, "rp256", a), (col, "std")])
    M.add("sdbamax", max(sd_ba), "{:.1f}")   # the largest standard deviation, rounded as in the tables
    sd_u = [uagg.loc[(e, era, "rp256"), (col, "std")] for e in ENC for era in ("none", "leace", "leace_db")
            for col in ("eer", "tar_fmr01", "hnsw_rank1")]
    M.add("sdutilmax", max(sd_u), "{:.1f}")
    # LEACE fit diagnostics
    lf = g[g.kind == "leace_fit"]
    ranks = pd.concat([lf["rank"], g[g.kind == "leace_db_fit"]["rank"]]).astype(int)
    M.add("leacerankmin", int(ranks.min()), "{:d}")
    M.add("leacerankmax", int(ranks.max()), "{:d}")
    M.set("leacecovafter", sci_up(lf.cov_after.max()))
    M.add("leacecovbefore", lf.cov_before.min(), "{:.3f}")
    M.add("leaceeditmin", 100 * lf.rel_edit_tgt.min(), "{:.1f}")
    M.add("leaceeditmax", 100 * lf.rel_edit_tgt.max(), "{:.1f}")
    for e in ENC:
        M.add(f"leaceedit{e}", 100 * lf[lf.enc == e].rel_edit_tgt.mean(), "{:.1f}")
    ldb = g[g.kind == "leace_db_fit"]
    M.set("leacedbcovtgt", sci_up(ldb.cov_after_tgt.max()))
    # utility of raw and protected pipelines
    for e in ENC:
        for cfg in CFG:
            M.add(f"u{e}{word(cfg)}eer", U(e, "none", cfg, "eer"), "{:.2f}")
            M.add(f"u{e}{word(cfg)}tar", U(e, "none", cfg, "tar_fmr01"), "{:.1f}")
            M.add(f"u{e}{word(cfg)}rankone", U(e, "none", cfg, "rank1"), "{:.1f}")
            M.add(f"u{e}{word(cfg)}hnsw", U(e, "none", cfg, "hnsw_rank1"), "{:.1f}")
            M.add(f"u{e}{word(cfg)}recall", U(e, "none", cfg, "hnsw_recall10"), "{:.1f}")
        # utility after joint LEACE (DEF and DB fits) on the protected pipelines of the erasure grid
        for era in ("leace", "leace_db"):
            for cfg in ("rp256", "bh512", "fi128_rp"):
                M.add(f"u{e}{word(era)}{word(cfg)}eer", U(e, era, cfg, "eer"), "{:.2f}")
                M.add(f"u{e}{word(era)}{word(cfg)}tar", U(e, era, cfg, "tar_fmr01"), "{:.1f}")
                M.add(f"u{e}{word(era)}{word(cfg)}hnsw", U(e, era, cfg, "hnsw_rank1"), "{:.1f}")

    # raw EER range of the encoders other than ctrl-vit (the weak verifiers)
    oth = [U(e, "none", "raw", "eer") for e in ENC if e != "ctrlvit"]
    if oth:
        M.add("uothersraweermin", min(oth), "{:.2f}")
        M.add("uothersraweermax", max(oth), "{:.2f}")

    # utility of single-attribute and joint LEACE on raw embeddings
    for e in ENC:
        for a in ATTR:
            M.add(f"usingle{a}{e}eer", U(e, f"leace_{a}", "raw", "eer"), "{:.2f}")
        single_eer = [U(e, f"leace_{a}", "raw", "eer") for a in ATTR]
        M.add(f"usingle{e}eermin", min(single_eer), "{:.2f}")
        M.add(f"usingle{e}eermax", max(single_eer), "{:.2f}")
        M.add(f"ujoint{e}eer", U(e, "leace", "raw", "eer"), "{:.2f}")
        M.add(f"ujointdb{e}eer", U(e, "leace_db", "raw", "eer"), "{:.2f}")
    for er in ATTR:
        for a in ATTR:
            M.add(f"single{er}{a}lin", np.mean([A(e, f"leace_{er}", "raw", a, "lin_ba") for e in ENC]))
            M.add(f"single{er}{a}knn", np.mean([A(e, f"leace_{er}", "raw", a, "knn_ba") for e in ENC]))
    # ---------------- single-attribute LEACE cross effects (raw, linear probe, mean over encoders) ----------------
    lines = []
    for er in ATTR:
        cells = [ATTR_NAME[er]]
        for a in ATTR:
            m, s = enc_mean_sd(att, f"leace_{er}", "raw", a, "lin_ba", ENC)
            if abs(m - np.mean([A(e, f"leace_{er}", "raw", a, "lin_ba") for e in ENC])) > 1e-9:
                raise SystemExit("mean over splits of encoder means differs from mean over encoders")
            cells.append(fmt_msd(m, s))
        lines.append(" & ".join(cells) + r" \\")
    cells = ["none"] + [fmt_msd(*enc_mean_sd(att, "none", "raw", a, "lin_ba", ENC)) for a in ATTR]
    lines.insert(0, " & ".join(cells) + r" \\ \midrule")
    (out / "generated" / "tab_single_rows.tex").write_text("\n".join(lines) + "\n")

    # ---------------- INLP figure ----------------
    if args.inlp:
        il = load(args.inlp)
        il = il[il.cfg == "raw"].copy()
        for col in ("src_lin", "src_mlp", "src_knn", "dev_lin", "dev_mlp", "dev_knn", "eer", "tar_fmr1", "tar_fmr01",
                    "rank1", "rank10"):
            il[col] = 100 * il[col]
        ia = il.groupby(["enc", "state"]).mean(numeric_only=True)
        from matplotlib.ticker import NullLocator
        from matplotlib.transforms import offset_copy
        fig, axes = plt.subplots(1, 3, figsize=(7.13, 2.9))
        order = ["0", "1", "2", "4", "8", "16", "32"]
        for i_e, e in enumerate(ENC):
            xs_ = [ia.loc[(e, s_), "dims_removed"] for s_ in order]
            for ax, col in ((axes[0], "src_lin"), (axes[1], "src_knn"), (axes[2], "eer")):
                ax.plot(xs_, [ia.loc[(e, s_), col] for s_ in order], marker=markers[e], color=colors[e],
                        label=ENC_NAME[e], zorder=3, **style)
                # the LEACE stars of all encoders lie at x = 8; a horizontal display offset per encoder (points,
                # centred on x = 8) keeps each one visible and leaves the plotted values unchanged
                shift = offset_copy(ax.transData, fig=fig, x=6.0 * (i_e - (len(ENC) - 1) / 2), y=0, units="points")
                ax.plot([8], [ia.loc[(e, "leace_src"), col]], marker="*", ms=11, color=colors[e], mec="#222222",
                        mew=0.6, ls="none", zorder=4, transform=shift)
        for ax, t in zip(axes, ("Source, linear probe", "Source, $k$-NN probe", "Verification EER")):
            ax.set_xscale("symlog", linthresh=8)
            ax.set_xticks([0, 8, 32, 256])
            ax.set_xticklabels(["0", "8", "32", "256"])
            ax.xaxis.set_minor_locator(NullLocator())  # symlog would add unlabelled ticks at 1, 10 and 100
            ax.set_xlabel("Removed directions")
            ax.set_title(t, fontweight="bold")
            ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[:2]:
            ax.axhline(100 / 9, color="#777777", lw=0.9, ls=(0, (4, 3)), zorder=1)
            ax.set_ylim(0, 90)
        axes[0].set_ylabel("Balanced accuracy (%)")
        axes[2].set_ylabel("EER (%)")
        axes[2].set_ylim(0, 36)
        h, l = axes[0].get_legend_handles_labels()
        h = h[:len(ENC)] + [Line2D([], [], marker="*", ms=11, color="#999999", mec="#222222", mew=0.6, ls="none")]
        l = l[:len(ENC)] + ["LEACE (source)"]
        fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
                   columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
        fig.savefig(out / "figures" / "fig3_inlp.pdf")
        plt.close(fig)
        for e in ENC:
            for s in order + ["leace_src", "leace_joint", "leace_db_joint", "db32", "db8"]:
                if (e, s) not in ia.index:
                    continue
                nm = word(s.replace("_", ""))
                M.add(f"inlp{e}{nm}srclin", ia.loc[(e, s), "src_lin"])
                M.add(f"inlp{e}{nm}srcknn", ia.loc[(e, s), "src_knn"])
                M.add(f"inlp{e}{nm}srcmlp", ia.loc[(e, s), "src_mlp"])
                M.add(f"inlp{e}{nm}eer", ia.loc[(e, s), "eer"], "{:.2f}")
                M.add(f"inlp{e}{nm}rankone", ia.loc[(e, s), "rank1"], "{:.1f}")
                M.add(f"inlp{e}{nm}dims", ia.loc[(e, s), "dims_removed"], "{:.0f}")
        (out / "generated" / "inlp_summary.csv").write_text(ia.round(2).to_csv())


    # ---------------- attacker label budget ----------------
    if args.budget and glob.glob(str(Path(args.budget) / "*.jsonl")):
        bd = load(args.budget)
        for col in ("lin_ba", "knn_ba"):
            bd[col] = 100 * bd[col]
        bagg = bd.groupby(["enc", "cfg", "attr", "frac"]).mean(numeric_only=True)
        fig, axes = plt.subplots(1, 4, figsize=(7.13, 2.75), sharey=True, sharex=True)
        for ax, a in zip(axes, ATTR):
            ax.axhline(100 * CHANCE[a], color="#777777", lw=0.9, ls=(0, (4, 3)), zorder=1)
            for e in ENC:
                fr = sorted(bd.frac.unique())
                xs_ = [bagg.loc[(e, "rp256", a, f), "n_train_fingers"] for f in fr]
                ax.plot(xs_, [bagg.loc[(e, "rp256", a, f), "knn_ba"] for f in fr], marker=markers[e],
                        color=colors[e], label=ENC_NAME[e], zorder=3, **style)
            ax.set_xscale("log")
            from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
            ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))    # 1,000 with a separator
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(1.5, 1300)
            ax.set_ylim(0, 100)
            ax.set_title(f"{ATTR_NAME[a]} (chance {100 * CHANCE[a]:.0f}%)", fontweight="bold")
            ax.set_xlabel("Labelled fingers")
            ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Balanced accuracy (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
                   columnspacing=1.2)
        fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=0.6)
        fig.savefig(out / "figures" / "fig4_budget.pdf")
        plt.close(fig)
        for a in ATTR:
            for f, nm in ((0.02, "two"), (0.05, "five"), (0.1, "ten"), (1.0, "all")):
                vals = [bagg.loc[(e, "rp256", a, f), "knn_ba"] for e in ENC]
                M.add(f"bud{a}{nm}knnmin", min(vals)); M.add(f"bud{a}{nm}knnmax", max(vals))
                for e in ENC:  # per encoder, for the ctrl-vit lead of the budget subsection
                    M.add(f"bud{a}{nm}knn{e}", bagg.loc[(e, "rp256", a, f), "knn_ba"])
                vals = [bagg.loc[(e, "rp256", a, f), "lin_ba"] for e in ENC]
                M.add(f"bud{a}{nm}linmin", min(vals)); M.add(f"bud{a}{nm}linmax", max(vals))
                nf = [bagg.loc[(e, "rp256", a, f), "n_train_fingers"] for e in ENC]
                M.add(f"bud{a}{nm}fingers", np.mean(nf), "{:.0f}")
                ni = [bagg.loc[(e, "rp256", a, f), "n_train"] for e in ENC]
                M.add(f"bud{a}{nm}imgs", np.mean(ni), "{:,.0f}")
                kk = bd[(bd.cfg == "rp256") & (bd.attr == a) & (bd.frac == f)].k_train
                M.add(f"bud{a}{nm}kmin", kk.min(), "{:.0f}")
                M.add(f"bud{a}{nm}kmax", kk.max(), "{:.0f}")
                # labelled impressions and neighbours actually used, k = min(15, n - 1) (run_budget.py)
                nn = bd[(bd.cfg == "rp256") & (bd.attr == a) & (bd.frac == f)].n_train
                M.add(f"bud{a}{nm}nmin", nn.min(), "{:.0f}")
                M.add(f"bud{a}{nm}nmax", nn.max(), "{:.0f}")
                M.add(f"bud{a}{nm}neighmin", min(15, nn.min() - 1), "{:.0f}")
                M.add(f"bud{a}{nm}neighmax", min(15, nn.max() - 1), "{:.0f}")
        (out / "generated" / "budget_summary.csv").write_text(bagg.round(3).to_csv())
        (out / "generated" / "supplement").mkdir(parents=True, exist_ok=True)
        sup = bd[bd.cfg == "rp256"].copy()
        # neighbours actually used by the k-NN probe (run_budget.py: k = min(15, n_train - 1))
        sup["k_neighbours"] = np.minimum(15, sup["n_train"] - 1)
        sup.groupby(["attr", "frac"])[["n_train", "n_train_fingers", "k_train", "k_neighbours"]].agg(
            ["mean", "min", "max"]).round(1).to_csv(out / "generated" / "supplement" / "label_budget_support.csv")

    # ---------------- image-format baseline ----------------
    if args.format and Path(args.format).exists():
        fb = json.loads(Path(args.format).read_text())
        fr = pd.DataFrame(fb["rows"])
        for a in ATTR:
            M.add(f"fmt{a}lin", 100 * fr[fr.attr == a].lin_ba.mean())
            M.add(f"fmt{a}knn", 100 * fr[fr.attr == a].knn_ba.mean())
            M.add(f"fmt{a}sizes", fb[f"distinct_sizes_{a}"], "{:d}")
        M.add("fmtsizes", fb["distinct_sizes"], "{:d}")

    if mlpg is not None:
        cm = att.groupby(["enc", "erasure", "cfg", "attr"])[["mlp_ba", "mlp_ba_orig"]].mean()
        d = cm.mlp_ba_orig - cm.mlp_ba          # built-in split minus grouped early stopping
        M.set("mlpgorigdmin", signed(d.min(), 1))
        M.set("mlpgorigdmax", signed(d.max(), 1))
        M.set("mlpgorigdmean", signed(d.mean(), 1))
        M.add("mlpgcells", len(d), "{:d}")
        rw = att[(att.erasure == "none") & (att.cfg == "raw")].groupby(["enc", "attr"])[
            ["lin_ba", "mlp_ba", "mlp_ba_orig", "knn_ba"]].mean()
        bd = (rw[["lin_ba", "mlp_ba_orig", "knn_ba"]].max(axis=1) - rw[["lin_ba", "mlp_ba", "knn_ba"]].max(axis=1)).abs()
        M.up("mlpgbestabs", bd.max(), 1)
    if args.revision:
        from aggregate_revision import revision
        revision(M, args.revision, att, uti, out, ENC, ATTR, CHANCE, ENC_NAME, ATTR_NAME, signed)
    if args.revision2:
        from aggregate_revision import revision2
        revision2(M, args.revision2, att, out, ENC, ATTR, signed)
    if args.geo:
        from aggregate_geo import geometry
        geometry(M, args.geo, att, uti, out, ATTR, CHANCE, mlpg)

    if args.corpus_stats:
        if not args.revision:
            raise SystemExit("--corpus-stats needs --revision (it reads the support tables written there)")
        write_partition(out, args.corpus_stats, M)
    if args.nfiq or args.dp or args.geo2:
        from aggregate_b import aggregate as agg_b
        agg_b(*(Path(v) if v else None for v in (args.nfiq, args.dp, args.geo2)), out, M)
    if args.c2a:
        from aggregate_c2a import aggregate as agg_c2a
        agg_c2a(Path(args.c2a), out, M, inlp_extra=Path(args.r2) / "inlpbal" if args.r2 else None)
    if args.c2b:
        from aggregate_c2b import aggregate as agg_c2b
        agg_c2b(Path(args.c2b), out, M, strict=not args.c2b_partial)
    if args.ablation:
        from aggregate_ablation import aggregate as agg_abl
        agg_abl(M, out, grid=args.grid, geo=args.geo, dporig=args.dporig, grid_old=args.grid_old, c2a=args.c2a,
                c2b=args.c2b)
    if args.r2:
        from aggregate_r2 import aggregate as agg_r2
        agg_r2(M, out, r2=args.r2, grid=args.grid, mlp_grouped=args.mlp_grouped)
    (out / "generated" / "numbers.tex").write_text(M.tex())
    agg.round(3).to_csv(out / "generated" / "attack_summary.csv")
    uagg.round(3).to_csv(out / "generated" / "utility_summary.csv")
    print(f"{len(M.d)} macros written")


if __name__ == "__main__":
    main()
