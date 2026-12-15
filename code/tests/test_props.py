"""Numerical checks of the paper's propositions and closed-form claims (synthetic data only).

Proposition 1 (full-dimensional orthonormal key): k-NN and k-means outputs are unchanged (the logistic part is
checked in test_core.test_linear_probe_invariant_under_orthonormal_key). Section 3.3: E||Q_m^T u||^2 = (m/d)||u||^2
for a Haar Q_m, and E[Hamming(sign(Q^T u), sign(Q^T v))] = theta/pi. Proposition 2: zero cross-covariance survives
every affine map. Section 4.3: the rank of the joint LEACE edit drops by one for each out-of-scope class that is a
function of the source. Section 4.2: a constant predictor has balanced accuracy 1/K.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score

from attrleak.core import Leace, haar_columns, onehot, probe_knn


def _toy(n=1200, d=24, k=4, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    x = rng.standard_normal((n, d)) + 1.5 * rng.standard_normal((k, d))[y]
    return x, np.array([f"c{v}" for v in y])


def test_prop1_knn_identical_under_full_orthogonal_key():
    x, y = _toy()
    q = haar_columns(x.shape[1], x.shape[1], seed=7)
    a = probe_knn(x[:800], y[:800], x[800:], y[800:], return_pred=True)
    b = probe_knn(x[:800] @ q, y[:800], x[800:] @ q, y[800:], return_pred=True)
    assert np.array_equal(a["pred"], b["pred"])


def test_prop1_kmeans_identical_under_full_orthogonal_key():
    x, _ = _toy()
    q = haar_columns(x.shape[1], x.shape[1], seed=3)
    la = KMeans(4, n_init=4, random_state=0).fit_predict(x)
    lb = KMeans(4, n_init=4, random_state=0).fit_predict(x @ q)
    assert np.array_equal(la, lb)


def test_haar_projection_scales_squared_distance_by_m_over_d():
    d, m = 64, 16
    u = np.random.default_rng(1).standard_normal(d)
    r = [np.sum((u @ haar_columns(d, m, seed=s)) ** 2) / np.sum(u ** 2) for s in range(4000)]
    assert abs(np.mean(r) - m / d) < 0.01


def test_biohash_expected_hamming_is_angle_over_pi():
    d = m = 32
    rng = np.random.default_rng(2)
    u, v = rng.standard_normal(d), rng.standard_normal(d)
    theta = np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    h = []
    for s in range(3000):
        q = haar_columns(d, m, seed=s)
        h.append(np.mean(np.sign(u @ q) != np.sign(v @ q)))
    assert abs(np.mean(h) - theta / np.pi) < 0.01


def test_prop2_affine_map_keeps_zero_cross_covariance():
    x, y = _toy()
    z, _ = onehot(y)
    xe = Leace().fit(x, z).transform(x)
    rng = np.random.default_rng(4)
    u = xe @ rng.standard_normal((x.shape[1], 10)) + rng.standard_normal(10)
    cov = (u - u.mean(0)).T @ (z - z.mean(0)) / len(u)
    assert np.abs(cov).max() < 1e-9


def test_joint_rank_drops_for_source_determined_out_of_scope_classes():
    # 9 sources; DEV defined on source 0 (10 codes + out-of-scope), IMP on sources 0-1 (3 + out-of-scope),
    # QUAL on source 2 (3 + out-of-scope). Each out-of-scope indicator is a function of the source, so the rank of
    # the joint edit is (9-1) + (11-1) + (4-1) + (4-1) - 3 = 21.
    rng = np.random.default_rng(5)
    n = 6000
    src = rng.integers(0, 9, n)
    dev = np.where(src == 0, rng.integers(0, 10, n), 10)
    imp = np.where(src <= 1, rng.integers(0, 3, n), 3)
    qual = np.where(src == 2, rng.integers(0, 3, n), 3)
    z = np.hstack([onehot(np.array([str(a) for a in v]))[0] for v in (src, dev, imp, qual)])
    x = rng.standard_normal((n, 64)) + z @ rng.standard_normal((z.shape[1], 64))
    assert Leace().fit(x, z).rank == 21
    # one QUAL out-of-scope image inside the QUAL source (as the three unscored CASIA-V5 images) restores one rank
    qual2 = qual.copy()
    qual2[np.flatnonzero(src == 2)[:4]] = 3
    z2 = np.hstack([onehot(np.array([str(a) for a in v]))[0] for v in (src, dev, imp, qual2)])
    assert Leace().fit(x, z2).rank == 22


def test_constant_predictor_has_chance_balanced_accuracy():
    y = np.repeat(np.arange(5), [500, 50, 20, 10, 5])
    assert balanced_accuracy_score(y, np.zeros_like(y)) == 1 / 5
