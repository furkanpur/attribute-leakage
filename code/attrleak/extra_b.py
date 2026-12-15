"""Helpers for the second set of revision analyses (scripts/run_extra2.py): per-class metrics, random galleries,
DEF-only quality tertiles and the near-duplicate screen. Pure numpy / scikit-learn; no data access."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from attrleak.core import OTHER

QUAL_TIERS = ("q1_low", "q2_mid", "q3_high")


# ----------------------------------------------------------------------------------------------------------------------
# Per-class metrics
# ----------------------------------------------------------------------------------------------------------------------
def class_order(y: np.ndarray) -> list[str]:
    """Fixed class order of an attribute: every in-scope class of the corpus, sorted (same order in every split)."""
    return [str(k) for k in np.unique(y[y != OTHER])]


def per_class(y_true: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    """Per-class precision, recall and F1 and the confusion counts (rows: true class, columns: predicted class) in the
    fixed class order. Macro averages run over the classes present among the test rows, so the macro recall equals
    scikit-learn's balanced accuracy; a class that is never predicted has precision 0."""
    y_true = np.asarray(y_true).astype(str)
    pred = np.asarray(pred).astype(str)
    cm = confusion_matrix(y_true, pred, labels=classes)
    if cm.sum() != len(y_true):
        raise ValueError("a label lies outside the fixed class order")
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)
    npred = cm.sum(0).astype(float)
    prec = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = sup > 0
    return {"classes": list(classes), "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "support": sup.astype(int).tolist(), "confusion": cm.astype(int).tolist(),
            "macro_p": float(prec[present].mean()), "macro_r": float(rec[present].mean()),
            "macro_f1": float(f1[present].mean()), "ba": float(rec[present].mean()), "k_test": int(present.sum())}


# ----------------------------------------------------------------------------------------------------------------------
# Galleries
# ----------------------------------------------------------------------------------------------------------------------
def gallery_seed(seed_idx: int, r: int) -> int:
    return 5_000_000 + 1000 * seed_idx + r


def random_gallery(ids: np.ndarray, tg: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One TGT image per finger drawn uniformly at random (the first of the finger's images in a random permutation of
    TGT); the other TGT images are the queries. Both are returned sorted."""
    perm = np.random.default_rng(seed).permutation(len(tg))
    first = {}
    for i in tg[perm]:
        first.setdefault(ids[i], i)
    gal = np.array(sorted(first.values()), dtype=np.int64)
    return gal, np.setdiff1d(tg, gal)


def gallery_order(gal: np.ndarray, qry: np.ndarray) -> np.ndarray:
    """Row order under which core.utility() enrols exactly `gal` (it enrols the first image of each finger)."""
    return np.concatenate([gal, qry])


def composition(labels: dict, rows: np.ndarray) -> dict:
    """Classes present among `rows` for every attribute (counts), and the number of distinct classes."""
    out = {}
    for a, y in labels.items():
        yy = y[rows]
        cls, cnt = np.unique(yy[yy != OTHER], return_counts=True)
        out[f"{a}_classes"] = {str(k): int(v) for k, v in zip(cls, cnt)}
        out[f"{a}_k"] = int(len(cls))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# DEF-only quality tertiles
# ----------------------------------------------------------------------------------------------------------------------
def def_tertile_labels(nfiq2: np.ndarray, src: np.ndarray, dd: np.ndarray,
                       names=QUAL_TIERS) -> tuple[np.ndarray, tuple[float, float]]:
    """QUAL tiers with cut points from the NFIQ 2 scores of the DEF CASIA-FingerprintV5 images only; the tier rule and
    the scope (CASIA-FingerprintV5 with a score) are those of core.load_corpus. `names`: low, mid, high labels."""
    q = np.asarray(nfiq2, dtype=float)
    in_q = (src == "casia_v5") & np.isfinite(q)
    ref = q[dd][in_q[dd]]
    if len(ref) < 3:
        raise ValueError("too few DEF images with a quality score")
    t1, t2 = np.quantile(ref, [1 / 3, 2 / 3])
    tier = np.where(q <= t1, names[0], np.where(q <= t2, names[1], names[2]))
    return np.where(in_q, tier, OTHER), (float(t1), float(t2))


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a).astype(str), np.asarray(b).astype(str)
    if len(a) == 0:
        return {"n": 0, "share_equal": float("nan"), "kappa": float("nan")}
    kap = float(cohen_kappa_score(a, b)) if len(np.union1d(a, b)) > 1 else 1.0
    return {"n": int(len(a)), "share_equal": float(np.mean(a == b)), "kappa": kap}


# ----------------------------------------------------------------------------------------------------------------------
# Near-duplicate screen
# ----------------------------------------------------------------------------------------------------------------------
def n_within_impostor_pairs(ids: np.ndarray, src: np.ndarray) -> int:
    """Pairs of different fingers within a source (fingers never span sources)."""
    _, ns = np.unique(src, return_counts=True)
    _, nf = np.unique(ids, return_counts=True)
    return int((ns.astype(np.int64) * (ns - 1) // 2).sum() - (nf.astype(np.int64) * (nf - 1) // 2).sum())


def _blocks(f: np.ndarray, block: int):
    n = len(f)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        s = f[i0:i1] @ f.T
        upper = np.arange(n)[None, :] > np.arange(i0, i1)[:, None]
        yield i0, s, upper


def dup_screen(f: np.ndarray, ids: np.ndarray, src: np.ndarray, fmr: float = 1e-5, block: int = 1024) -> dict:
    """Two passes over all image pairs (cosine of the unit rows of `f`).

    Pass 1: the strict threshold, i.e. the FMR = `fmr` operating point of the within-source impostor scores under the
    convention of core.eer_tar (a pair matches when its score exceeds the threshold), and the maximum within-source
    impostor score. Pass 2: every pair of different fingers whose score exceeds the strict threshold.
    """
    _, inv = np.unique(ids, return_inverse=True)
    _, sinv = np.unique(src, return_inverse=True)
    n_imp = n_within_impostor_pairs(ids, src)
    idx = int(np.ceil((1 - fmr) * n_imp)) - 1           # position of the threshold in the ascending impostor scores
    k = n_imp - idx                                     # scores at or above that position
    top = np.empty(0)
    for i0, s, upper in _blocks(f, block):
        r = np.arange(i0, i0 + len(s))
        m = upper & (sinv[None, :] == sinv[r][:, None]) & (inv[None, :] != inv[r][:, None])
        v = s[m]
        if len(v) > k:
            v = np.partition(v, len(v) - k)[len(v) - k:]
        top = np.concatenate([top, v])
        if len(top) > k:
            top = np.partition(top, len(top) - k)[len(top) - k:]
    thr = float(top.min())
    thr_max = float(top.max())
    pi, pj, ps = [], [], []
    for i0, s, upper in _blocks(f, block):
        r = np.arange(i0, i0 + len(s))
        m = upper & (inv[None, :] != inv[r][:, None]) & (s > thr)
        a, b = np.nonzero(m)
        pi.append(a + i0)
        pj.append(b)
        ps.append(s[a, b])
    pi, pj, ps = np.concatenate(pi), np.concatenate(pj), np.concatenate(ps)
    return {"n_imp_within": n_imp, "k_top": int(k), "thr": thr, "thr_max": thr_max, "pi": pi, "pj": pj, "ps": ps,
            "fmr_at_thr": float(np.sum(top > thr) / n_imp)}


def set_pair_counts(pi: np.ndarray, pj: np.ndarray, sp: dict) -> dict:
    """How many pairs fall in different partitions of a split, in total and per partition pair."""
    n = int(max([0] + [int(v.max()) + 1 for v in sp.values() if len(v)]))
    part = np.full(n, "", dtype=object)
    for k, v in sp.items():
        part[v] = k
    a, b = part[pi], part[pj]
    diff = a != b
    keys = ["-".join(sorted((x, y))) for x, y in zip(a[diff], b[diff])]
    kk, cnt = np.unique(np.array(keys, dtype=str), return_counts=True) if keys else ([], [])
    return {"n_pairs": int(len(pi)), "n_cross_set": int(diff.sum()),
            "by_set_pair": {str(x): int(y) for x, y in zip(kk, cnt)}}
