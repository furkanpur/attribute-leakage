"""Auxiliary-attribute leakage in raw and cancelable fingerprint embeddings: data, transforms, erasure, attacks, utility.

Real biometric embeddings are only loaded inside the network-less experiment container; this module never writes
embeddings, only aggregate metrics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, f1_score,
                             normalized_mutual_info_score, r2_score)
from sklearn.neural_network import MLPClassifier

from attrleak.precondition import FisherIsotropic, PCAWhiten

EPS = 1e-12

# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------
ENCODERS = {  # name -> (mount, file, dim)
    "vitb": ("/data/vit", "emb_vitb.npy", 768),
    "vitl": ("/data/vit", "emb_vitl.npy", 1024),
    "fingervit": ("/data/grip", "emb_fingervit.npy", 1536),
    # v5: flx's preprocessing for real images, the variant selected on the DEF images of split 0
    # (scripts/extract_deepprint.py, scripts/select_deepprint.py); the first extraction is kept as 'deepprintorig'
    "deepprint": ("/data/dp", "emb_deepprint.npy", 512),
    "deepprintorig": ("/data/grip", "emb_deepprint.npy", 512),
    "ctrlvit": ("/data/ctrl", "emb_ctrlvit.npy", 768),
    # identity-training control (scripts/r2_extract_dinov2.py): ctrl-vit's backbone before fine-tuning, same recipe
    "dinov2b": ("/data/r2", "emb_dinov2b.npy", 768),
    # image-format control (scripts/extract_geo.py): geometry-standardised inputs, see attrleak/geometry.py
    "ctrlvitpad": ("/data/geo", "emb_ctrlvit_pad.npy", 768),
    "ctrlvitcrop": ("/data/geo", "emb_ctrlvit_crop.npy", 768),
    "vitbpad": ("/data/geo", "emb_vitb_pad.npy", 768),
    "vitbcrop": ("/data/geo", "emb_vitb_crop.npy", 768),
    "vitlpad": ("/data/geo2", "emb_vitl_pad.npy", 1024),
    "vitlcrop": ("/data/geo2", "emb_vitl_crop.npy", 1024),
    "fingervitpad": ("/data/geo2", "emb_fingervit_pad.npy", 1536),
    "fingervitcrop": ("/data/geo2", "emb_fingervit_crop.npy", 1536),
    "deepprintpad": ("/data/geo2", "emb_deepprint_pad.npy", 512),
    "deepprintcrop": ("/data/geo2", "emb_deepprint_crop.npy", 512),
}
# Sources whose subject key separates persons; elsewhere the finger is the grouping unit.
SUBJECT_SOURCES = {"casia_v5", "casia_ageing", "sd301", "sd302", "crossmatch", "uareu"}
NIST = ("sd301", "sd302")
ATTRS = ("src", "dev", "imp", "qual")
OTHER = "~other"


@dataclass
class Corpus:
    man: pd.DataFrame          # one row per image, aligned with every embedding matrix
    labels: dict               # attr -> np.ndarray[str] (OTHER outside the attribute's scope)
    nfiq2: np.ndarray          # float, NaN where missing
    ids: np.ndarray            # finger identity
    groups: np.ndarray         # split unit (subject where meaningful, else finger)


def load_corpus(manifest: str | Path, grip_manifest: str | Path) -> Corpus:
    man = pd.read_parquet(manifest).reset_index(drop=True)
    grip = pd.read_csv(grip_manifest, usecols=["path", "nfiq2"], dtype=str, keep_default_na=False)
    nfiq_csv = os.environ.get("ATTRLEAK_NFIQ_CSV")   # v5: NFIQ 2 v2.3.0 scores (scripts/nfiq2_prepare.py)
    if nfiq_csv:
        alt = pd.read_csv(nfiq_csv, usecols=["path", "nfiq2"], dtype=str, keep_default_na=False)
        grip = grip.drop(columns=["nfiq2"]).merge(alt, on="path", how="left", validate="one_to_one")
    m = man.merge(grip, on="path", how="left", validate="one_to_one")
    if not (m["path"].to_numpy() == man["path"].to_numpy()).all():
        raise RuntimeError("row order changed in merge")
    src = m["source"].astype(str).to_numpy()
    q = pd.to_numeric(m["nfiq2"], errors="coerce").to_numpy(dtype=float)
    dev = np.where(src == "sd302", m["device"].astype(str).to_numpy(), OTHER)
    imp = np.where(np.isin(src, NIST), m["capture"].astype(str).to_numpy(), OTHER)
    in_q = (src == "casia_v5") & np.isfinite(q)
    t1, t2 = np.quantile(q[in_q], [1 / 3, 2 / 3])
    tier = np.where(q <= t1, "q1_low", np.where(q <= t2, "q2_mid", "q3_high"))
    qual = np.where(in_q, tier, OTHER)
    ids = m["identity"].astype(str).to_numpy()
    groups = np.where(np.isin(src, list(SUBJECT_SOURCES)), np.char.add(np.char.add(src.astype(str), ":s:"),
                                                                      m["subject"].astype(str).to_numpy()), ids)
    labels = {"src": src, "dev": dev, "imp": imp, "qual": qual}
    c = Corpus(man=man, labels=labels, nfiq2=q, ids=ids, groups=groups.astype(str))
    c.qual_cuts = (float(t1), float(t2))
    c.nfiq_source = nfiq_csv or "compilation manifest"
    return c


def load_embeddings(name: str) -> np.ndarray:
    mount, fname, dim = ENCODERS[name]
    x = np.load(Path(mount) / fname).astype(np.float64)
    if x.shape[1] != dim:
        raise ValueError(f"{name}: dim {x.shape[1]} != {dim}")
    return x


def split_groups(c: Corpus, seed: int, frac=(0.4, 0.3, 0.3)) -> dict:
    """Group-disjoint DEF / ATK / TGT partition, stratified by source (each source split separately)."""
    rng = np.random.default_rng(seed)
    part = np.empty(len(c.ids), dtype=object)
    src = c.labels["src"]
    for s in np.unique(src):
        g = np.unique(c.groups[src == s])
        rng.shuffle(g)
        n = len(g)
        n_def = max(1, int(round(frac[0] * n)))
        n_atk = max(1, int(round(frac[1] * n)))
        if n - n_def - n_atk < 1:
            n_def = n_def - 1 if n_def > 1 else n_def
        assign = {}
        for i, gg in enumerate(g):
            assign[gg] = "def" if i < n_def else "atk" if i < n_def + n_atk else "tgt"
        mask = src == s
        part[mask] = [assign[gg] for gg in c.groups[mask]]
    out = {k: np.flatnonzero(part == k) for k in ("def", "atk", "tgt")}
    # Disjointness checks: groups and finger identities never cross partitions.
    for a, b in (("def", "atk"), ("def", "tgt"), ("atk", "tgt")):
        if set(c.groups[out[a]]) & set(c.groups[out[b]]) or set(c.ids[out[a]]) & set(c.ids[out[b]]):
            raise RuntimeError(f"partition overlap {a}/{b}")
    return out


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), EPS)


def onehot(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cls, inv = np.unique(labels, return_inverse=True)
    z = np.zeros((len(labels), len(cls)))
    z[np.arange(len(labels)), inv] = 1.0
    return z, cls


# ----------------------------------------------------------------------------------------------------------------------
# Concept erasure (fitted on DEF only, applied before any keyed transform)
# ----------------------------------------------------------------------------------------------------------------------
class Leace:
    """LEACE (Belrose et al., 2023): r(x) = x - W^+ P W (x - mu), W = Sigma_xx^{-1/2}, P = proj. onto col(W Sigma_xz).

    Guarantees Cov(r(x), z) = 0 on the fitting data, i.e. every class mean of z equals the overall mean, so no
    linear predictor of z beats a constant one on that data, with the least mean squared Mahalanobis edit.
    """

    def __init__(self, rtol: float = 1e-10):
        self.rtol = rtol

    def fit(self, x: np.ndarray, z: np.ndarray) -> "Leace":
        self.mu = x.mean(0)
        xc = x - self.mu
        zc = z - z.mean(0)
        sxx = xc.T @ xc / len(x)
        sxz = xc.T @ zc / len(x)
        w, v = np.linalg.eigh(sxx)
        keep = w > self.rtol * w.max()
        v, w = v[:, keep], w[keep]
        self.w_whiten = (v / np.sqrt(w)) @ v.T          # W
        self.w_unwhiten = (v * np.sqrt(w)) @ v.T        # W^+
        a = self.w_whiten @ sxz
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        u = u[:, s > 1e-8 * max(s.max(), EPS)]
        self.rank = u.shape[1]
        self.left = self.w_unwhiten @ u                 # d x r
        self.right = u.T @ self.w_whiten                # r x d
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x - ((x - self.mu) @ self.right.T) @ self.left.T


class Inlp:
    """Iterative nullspace projection (Ravfogel et al., 2020) with multinomial logistic classifiers."""

    def __init__(self, iters: int, seed: int = 0, c: float = 1.0, tol: float = 1e-4, max_iter: int = 2000):
        self.iters, self.seed, self.c, self.tol, self.max_iter = iters, seed, c, tol, max_iter

    def fit(self, x: np.ndarray, y: np.ndarray, record=(1, 2, 4, 8, 16, 32)) -> "Inlp":
        self.mu = x.mean(0)
        xc = x - self.mu
        d = x.shape[1]
        # One global scalar so that the mean squared coordinate is one: the solver's tolerance is then meaningful
        # (with unit-norm embeddings the coordinates are ~1/sqrt(d) and the gradient at zero falls below the
        # tolerance once the strongest directions are removed, which stalls INLP). Directions are unchanged.
        self.scale = np.sqrt(np.mean(np.sum(xc ** 2, 1)) / d) + EPS
        basis = np.zeros((d, 0))
        self.snapshots = {}
        self.weight_norms = []
        for t in range(1, self.iters + 1):
            proj = (xc - (xc @ basis) @ basis.T) / self.scale
            clf = LogisticRegression(C=self.c, class_weight="balanced", max_iter=self.max_iter, tol=self.tol)
            clf.fit(proj, y)
            self.weight_norms.append(float(np.linalg.norm(clf.coef_)))
            w = clf.coef_.T                               # d x k (k = 1 for two classes)
            w = w - basis @ (basis.T @ w)
            q, r = np.linalg.qr(w)
            q = q[:, np.abs(np.diag(r)) > 1e-10]
            basis = np.linalg.qr(np.hstack([basis, q]))[0]
            if t in record:
                self.snapshots[t] = basis.copy()
        self.basis = basis
        return self

    def transform_at(self, x: np.ndarray, t: int) -> np.ndarray:
        b = self.snapshots[t]
        xc = x - self.mu
        return x - (xc @ b) @ b.T


# ----------------------------------------------------------------------------------------------------------------------
# Keyed cancelable transforms
# ----------------------------------------------------------------------------------------------------------------------
def haar_columns(d_in: int, d_out: int, seed: int) -> np.ndarray:
    """Key-seeded orthonormal projection (d_in x d_out, orthonormal columns)."""
    if d_out > d_in:
        raise ValueError(f"d_out {d_out} > d_in {d_in}")
    g = np.random.default_rng(seed).standard_normal((d_in, d_out))
    q, r = np.linalg.qr(g)
    return q * np.sign(np.diag(r))


CONFIGS = ("raw", "rp_full", "rp256", "rp128", "bh512", "bh256", "pca128_rp", "fi128_rp")


def make_templates(cfg: str, x: np.ndarray, x_def: np.ndarray, ids_def: np.ndarray, key_seed: int,
                   p0: int) -> tuple[np.ndarray, bool]:
    """Protected templates for all rows; returns (templates, is_binary). Pre-conditioners are fitted on DEF rows."""
    d = x.shape[1]
    if cfg == "raw":
        return x.copy(), False
    if cfg.startswith("rp"):
        k = d if cfg == "rp_full" else int(cfg[2:])
        return x @ haar_columns(d, k, key_seed), False
    if cfg.startswith("bh"):
        k = min(int(cfg[2:]), d)
        return np.where(x @ haar_columns(d, k, key_seed) >= 0, 1.0, -1.0), True
    if cfg == "pca128_rp":
        g = PCAWhiten(128, 1.0).fit(x_def)
        return g.transform(x) @ haar_columns(128, 128, key_seed), False
    if cfg == "fi128_rp":
        g = FisherIsotropic(128, min(p0, d - 1)).fit(x_def, ids_def)
        return g.transform(x) @ haar_columns(128, 128, key_seed), False
    raise ValueError(cfg)


# ----------------------------------------------------------------------------------------------------------------------
# Attacks
# ----------------------------------------------------------------------------------------------------------------------
def _scale(f_train: np.ndarray, *fs):
    """One global scalar (rotation-invariant): mean per-coordinate second moment of the training rows = 1."""
    s = np.sqrt(np.mean(np.sum(f_train ** 2, 1)) / f_train.shape[1]) + EPS
    return [f_train / s] + [f / s for f in fs]


def _balanced_resample(y: np.ndarray, rng, cap: int = 800) -> np.ndarray:
    cls = np.unique(y)
    take = []
    per = [min(int((y == c).sum()), cap) for c in cls]
    target = max(per)
    for c, n in zip(cls, per):
        idx = np.flatnonzero(y == c)
        base = rng.choice(idx, size=n, replace=False)
        extra = rng.choice(base, size=target - n, replace=True) if target > n else np.empty(0, dtype=int)
        take.append(np.concatenate([base, extra]))
    out = np.concatenate(take)
    rng.shuffle(out)
    return out


def probe_linear(f_tr, y_tr, f_te, y_te, c: float = 1.0, return_pred: bool = False) -> dict:
    a, b = _scale(f_tr, f_te)
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, tol=1e-4).fit(a, y_tr)
    p = clf.predict(b)
    out = {"ba": balanced_accuracy_score(y_te, p), "f1": f1_score(y_te, p, average="macro")}
    if return_pred:
        out["pred"] = p
    return out


def probe_mlp(f_tr, y_tr, f_te, y_te, seed: int) -> dict:
    a, b = _scale(f_tr, f_te)
    rng = np.random.default_rng(seed)
    idx = _balanced_resample(y_tr, rng)
    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=10, max_iter=300, random_state=seed).fit(a[idx], y_tr[idx])
    p = clf.predict(b)
    return {"ba": balanced_accuracy_score(y_te, p), "f1": f1_score(y_te, p, average="macro")}


def knn_indices(f_tr, f_te, k: int = 15) -> np.ndarray:
    """Indices of the k cosine nearest reference rows of every test row (unordered within the k)."""
    a, b = l2n(f_tr), l2n(f_te)
    out = np.empty((len(b), k), dtype=np.int64)
    for i in range(0, len(b), 2048):
        s = b[i:i + 2048] @ a.T
        out[i:i + 2048] = np.argpartition(-s, k, axis=1)[:, :k]
    return out


def probe_knn(f_tr, y_tr, f_te, y_te, k: int = 15, return_pred: bool = False) -> dict:
    """Class-balanced cosine k-NN: the attacker's labelled templates act as the reference set."""
    cls, inv = np.unique(y_tr, return_inverse=True)
    prior = np.bincount(inv, minlength=len(cls)) / len(inv)
    lab = inv[knn_indices(f_tr, f_te, k)]
    votes = np.stack([(lab == j).sum(1) / prior[j] for j in range(len(cls))], axis=1)
    p = cls[votes.argmax(1)]
    out = {"ba": balanced_accuracy_score(y_te, p), "f1": f1_score(y_te, p, average="macro")}
    if return_pred:
        out["pred"] = p
    return out


def cluster_attack(f_te, y_te, seed: int) -> dict:
    """Key-free, label-free adversary: k-means with as many clusters as attribute classes on the stolen templates."""
    k = len(np.unique(y_te))
    lab = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(l2n(f_te))
    return {"nmi": normalized_mutual_info_score(y_te, lab), "ari": adjusted_rand_score(y_te, lab)}


def quality_regression(f_tr, q_tr, f_te, q_te) -> dict:
    a, b = _scale(f_tr, f_te)
    r = Ridge(alpha=1.0).fit(a, q_tr)
    return {"r2": r2_score(q_te, r.predict(b))}


# ----------------------------------------------------------------------------------------------------------------------
# Biometric utility
# ----------------------------------------------------------------------------------------------------------------------
def eer_tar(gen: np.ndarray, imp: np.ndarray) -> dict:
    """EER by linear interpolation of the ROC between consecutive score thresholds, and TAR at FMR 1% and 0.1%.

    FMR(t) - FNMR(t) is non-increasing in t, so the crossing is located by bisection over the sorted union of
    scores without materialising the union.
    """
    gen = np.sort(np.asarray(gen, dtype=np.float64))
    imp = np.sort(np.asarray(imp, dtype=np.float64))
    ng, ni = len(gen), len(imp)

    def rates(t):
        return 1.0 - np.searchsorted(imp, t, side="left") / ni, np.searchsorted(gen, t, side="left") / ng

    # candidate thresholds: k-th smallest element of the merged sorted arrays, found by bisection on rank
    def kth(k):
        lo, hi = max(0, k - ni), min(k, ng)      # number taken from gen
        while lo < hi:
            a = (lo + hi) // 2
            b = k - a
            if b > 0 and a < ng and imp[b - 1] > gen[a]:
                lo = a + 1
            else:
                hi = a
        a, b = lo, k - lo
        cands = []
        if a < ng:
            cands.append(gen[a])
        if b < ni:
            cands.append(imp[b])
        return min(cands)

    total = ng + ni
    lo, hi = 0, total - 1
    fm, fn = rates(kth(lo))
    fm_hi, fn_hi = rates(kth(hi))
    if fm - fn <= 0:
        eer = float(fn)
    elif fm_hi - fn_hi > 0:
        eer = float(fm_hi)
    else:
        while hi - lo > 1:                        # invariant: diff(kth(lo)) > 0 >= diff(kth(hi))
            mid = (lo + hi) // 2
            fm, fn = rates(kth(mid))
            if fm - fn > 0:
                lo = mid
            else:
                hi = mid
        t0, t1 = kth(lo), kth(hi)
        fm0, fn0 = rates(t0)
        fm1, fn1 = rates(t1)
        d1, d2 = fm0 - fn0, fm1 - fn1
        if t0 == t1 or d1 == d2:
            eer = float(fn1)
        else:
            al = d1 / (d1 - d2)
            eer = float((1 - al) * fn0 + al * fn1)
    out = {"eer": eer}
    for name, target in (("tar_fmr1", 1e-2), ("tar_fmr01", 1e-3)):
        t = imp[int(np.ceil((1 - target) * len(imp))) - 1]     # threshold with FMR <= target (score > t)
        out[name] = float(np.mean(gen > t))
    return out


def utility(t: np.ndarray, ids: np.ndarray, binary: bool, hnsw: bool = True) -> dict:
    """Verification over all TGT pairs and closed-set identification (first image enrolled, the rest probes)."""
    f = l2n(t).astype(np.float32)
    s = f @ f.T
    n = len(f)
    _, inv = np.unique(ids, return_inverse=True)
    gen_parts, imp_parts = [], []
    for i in range(n - 1):                     # upper triangle row by row: no n^2 index arrays
        row = s[i, i + 1:]
        m = inv[i + 1:] == inv[i]
        gen_parts.append(row[m])
        imp_parts.append(row[~m])
    gen = np.concatenate(gen_parts)
    imp = np.concatenate(imp_parts)
    del gen_parts, imp_parts
    out = eer_tar(gen, imp)
    del gen, imp
    # identification
    order = np.arange(len(ids))
    first = {}
    for i in order:
        first.setdefault(ids[i], i)
    gal = np.array(sorted(first.values()))
    probes = np.setdiff1d(order, gal)
    gid, pid = ids[gal], ids[probes]
    sg = s[np.ix_(probes, gal)]
    top = np.argsort(-sg, axis=1)[:, :10]
    hit = gid[top] == pid[:, None]
    out["rank1"] = float(hit[:, 0].mean())
    out["rank10"] = float(hit.any(1).mean())
    if hnsw:
        import faiss
        faiss.omp_set_num_threads(1)
        if binary:
            bits = np.packbits(t > 0, axis=1)
            idx = faiss.IndexBinaryHNSW(t.shape[1], 16)
            idx.hnsw.efConstruction = 200
            idx.add(bits[gal])
            idx.hnsw.efSearch = 100
            _, nn = idx.search(bits[probes], 10)
        else:
            idx = faiss.IndexHNSWFlat(f.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
            idx.add(f[gal])
            idx.hnsw.efSearch = 100
            _, nn = idx.search(f[probes], 10)
        nn = np.where(nn < 0, 0, nn)
        out["hnsw_rank1"] = float((gid[nn[:, 0]] == pid).mean())
        # tie-aware recall@10: HNSW results whose exact score reaches the exact 10th score
        kth = np.take_along_axis(sg, top[:, 9:10], 1)
        found = np.take_along_axis(sg, nn, 1)
        out["hnsw_recall10"] = float(np.minimum((found >= kth - 1e-6).sum(1), 10).mean() / 10)
    return out
