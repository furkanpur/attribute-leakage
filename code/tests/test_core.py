"""Unit tests on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from attrleak.core import (Inlp, Leace, eer_tar, haar_columns, l2n, make_templates, onehot, probe_knn,
                           probe_linear, split_groups, Corpus, OTHER, cluster_attack)


def _toy(n=1500, d=40, k=4, seed=0, shift=1.5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    means = rng.standard_normal((k, d)) * shift
    x = rng.standard_normal((n, d)) + means[y]
    return x, np.array([f"c{v}" for v in y])


def test_leace_zero_cross_covariance_and_linear_guarding():
    xa, ya = _toy(n=3000)
    x, y, xt, yt = xa[:1500], ya[:1500], xa[1500:], ya[1500:]
    z, _ = onehot(y)
    er = Leace().fit(x, z)
    xe = er.transform(x)
    cov = (xe - xe.mean(0)).T @ (z - z.mean(0)) / len(x)
    assert np.abs(cov).max() < 1e-10
    assert er.rank == 3                                  # k - 1 for a one-hot variable
    # class means coincide after erasure
    m = np.stack([xe[y == c].mean(0) for c in np.unique(y)])
    assert np.abs(m - xe.mean(0)).max() < 1e-8
    # a linear probe on held-out data drops to near chance, it was far above before
    before = probe_linear(x, y, xt, yt)["ba"]
    after = probe_linear(xe, y, er.transform(xt), yt)["ba"]
    assert before > 0.9 and after < 0.4


def test_leace_composes_with_any_linear_key():
    x, y = _toy()
    z, _ = onehot(y)
    xe = Leace().fit(x, z).transform(x)
    q = haar_columns(x.shape[1], 16, seed=3)            # m < d keyed projection
    t = xe @ q
    cov = (t - t.mean(0)).T @ (z - z.mean(0)) / len(x)
    assert np.abs(cov).max() < 1e-10


def test_linear_probe_invariant_under_orthonormal_key():
    xa, ya = _toy(n=3000, d=30)
    x, y, xt, yt = xa[:1500], ya[:1500], xa[1500:], ya[1500:]
    q = haar_columns(30, 30, seed=11)
    a = probe_linear(x, y, xt, yt)
    b = probe_linear(x @ q, y, xt @ q, yt)
    assert abs(a["ba"] - b["ba"]) < 1e-6
    ka = probe_knn(x, y, xt, yt)
    kb = probe_knn(x @ q, y, xt @ q, yt)
    assert abs(ka["ba"] - kb["ba"]) < 1e-12


def test_inlp_removes_directions():
    x, y = _toy()
    inl = Inlp(4).fit(x, y, record=(1, 2, 4))
    assert inl.snapshots[1].shape[1] <= 4
    assert inl.snapshots[4].shape[1] >= inl.snapshots[1].shape[1]
    b = inl.snapshots[4]
    assert np.allclose(b.T @ b, np.eye(b.shape[1]), atol=1e-8)
    xe = inl.transform_at(x, 4)
    assert np.abs((xe - xe.mean(0)) @ b).max() < 1e-8


def test_eer_and_tar():
    rng = np.random.default_rng(0)
    gen = rng.normal(2, 1, 20000)
    imp = rng.normal(0, 1, 200000)
    out = eer_tar(gen, imp)
    # EER of two unit Gaussians 2 apart: Phi(-1) = 0.1587
    assert abs(out["eer"] - 0.1587) < 0.01
    assert abs(out["tar_fmr1"] - (1 - 0.6255)) < 0.02   # P(gen > 2.326) for N(2,1)
    perfect = eer_tar(np.array([1.0, 0.9]), np.array([0.1, 0.2]))
    assert perfect["eer"] == 0.0


def test_templates_shapes_and_binary():
    x = l2n(np.random.default_rng(0).standard_normal((300, 64)))
    ids = np.repeat(np.arange(60), 5).astype(str)
    for cfg, k in (("raw", 64), ("rp_full", 64), ("rp256", None), ("bh512", None)):
        if k is None:
            continue
        t, b = make_templates(cfg, x, x, ids, 1, 32)
        assert t.shape == (300, k)
    t, b = make_templates("bh512", x, x, ids, 1, 32)   # capped at d
    assert b and t.shape == (300, 64) and set(np.unique(t)) <= {-1.0, 1.0}


def test_split_is_group_disjoint_and_stratified():
    rng = np.random.default_rng(0)
    n = 2000
    src = rng.choice(["a", "b", "c"], n)
    subj = rng.integers(0, 40, n).astype(str)
    fing = np.char.add(subj, rng.choice(["L", "R"], n))
    ids = np.char.add(np.char.add(src.astype(str), ":"), fing)
    man = pd.DataFrame({"source": src})
    c = Corpus(man=man, labels={"src": src}, nfiq2=np.zeros(n), ids=ids,
               groups=np.char.add(np.char.add(src.astype(str), ":s:"), subj))
    sp = split_groups(c, 3)
    assert sum(len(v) for v in sp.values()) == n
    for part in sp.values():
        assert set(src[part]) == {"a", "b", "c"}


def test_cluster_attack_finds_separated_clusters():
    x, y = _toy(shift=6.0)
    r = cluster_attack(x, y, 0)
    assert r["nmi"] > 0.9


def _eer_union_reference(gen, imp):
    gen = np.sort(gen.astype(np.float64)); imp = np.sort(imp.astype(np.float64))
    thr = np.unique(np.concatenate([gen, imp]))
    fnmr = np.searchsorted(gen, thr, side="left") / len(gen)
    fmr = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)
    diff = fmr - fnmr
    i = int(np.argmax(diff <= 0))
    if i == 0:
        return float(fnmr[0])
    d1, d2 = diff[i - 1], diff[i]
    al = d1 / (d1 - d2) if d1 != d2 else 0.0
    return float((1 - al) * fnmr[i - 1] + al * fnmr[i])


def test_eer_bisection_matches_union_reference():
    rng = np.random.default_rng(7)
    for trial in range(200):
        ng, ni = rng.integers(2, 300), rng.integers(2, 3000)
        sep = rng.uniform(-1, 3)
        gen = rng.normal(sep, 1, ng)
        imp = rng.normal(0, 1, ni)
        if trial % 3 == 0:                       # heavy ties
            gen, imp = np.round(gen, 1), np.round(imp, 1)
        assert abs(eer_tar(gen, imp)["eer"] - _eer_union_reference(gen, imp)) < 1e-12, trial


def test_utility_on_toy_identities():
    from attrleak.core import utility
    rng = np.random.default_rng(1)
    centers = rng.standard_normal((50, 32)) * 3
    ids = np.repeat(np.arange(50), 4).astype(str)
    x = centers[np.repeat(np.arange(50), 4)] + rng.standard_normal((200, 32))
    u = utility(x, ids, binary=False)
    assert u["eer"] < 0.05 and u["rank1"] > 0.9 and u["hnsw_recall10"] > 0.9


def test_inlp_keeps_removing_directions_on_unit_norm_data():
    # many classes in a high dimension, unit-norm rows: INLP must not stall after a few iterations
    rng = np.random.default_rng(3)
    k, d, n = 9, 256, 4000
    y = rng.integers(0, k, n)
    means = rng.standard_normal((k, d))
    x = l2n(rng.standard_normal((n, d)) + 0.8 * means[y])
    labels = np.array([f"c{v}" for v in y])
    inl = Inlp(16, tol=1e-4, max_iter=1000).fit(x, labels, record=(1, 4, 16))
    dims = [inl.snapshots[t].shape[1] for t in (1, 4, 16)]
    assert dims[0] == k - 1 and dims[1] > dims[0] and dims[2] > dims[1], dims
