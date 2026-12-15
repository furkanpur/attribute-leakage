"""Helpers for the class-imbalance, hyperparameter and CPU-cost analyses (scripts/run_imbalance_hyper.py).

Every probe here reproduces the corresponding probe of attrleak.core (or run_revision.probe_mlp_grouped) at its
default settings; the variants only switch off class weighting, change one hyperparameter, or weight the eraser's
fitting rows. Nothing here reads or writes data.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

from attrleak.core import EPS, Leace, _balanced_resample, _scale, l2n


# ----------------------------------------------------------------------------------------------------------------------
# Probes with switchable class weighting and hyperparameters
# ----------------------------------------------------------------------------------------------------------------------
def linear(f_tr, y_tr, f_te, y_te, c: float = 1.0, balanced: bool = True, return_pred: bool = False) -> dict:
    """core.probe_linear with a free C and optional class weighting (balanced=True, c=1 is core.probe_linear)."""
    a, b = _scale(f_tr, f_te)
    clf = LogisticRegression(C=c, class_weight="balanced" if balanced else None, max_iter=3000, tol=1e-4)
    p = clf.fit(a, y_tr).predict(b)
    out = {"ba": float(balanced_accuracy_score(y_te, p))}
    if return_pred:
        out["pred"] = p
    return out


def sorted_neighbours(f_tr, f_te, k: int) -> np.ndarray:
    """Indices of the k cosine nearest reference rows of every test row, nearest first."""
    a, b = l2n(f_tr), l2n(f_te)
    k = min(k, len(a))
    out = np.empty((len(b), k), dtype=np.int64)
    for i in range(0, len(b), 2048):
        s = b[i:i + 2048] @ a.T
        part = np.argpartition(-s, k - 1, axis=1)[:, :k] if k < len(a) else np.tile(np.arange(len(a)), (len(s), 1))
        order = np.argsort(-np.take_along_axis(s, part, 1), axis=1, kind="stable")
        out[i:i + 2048] = np.take_along_axis(part, order, 1)
    return out


def knn_from_neighbours(nn: np.ndarray, y_tr: np.ndarray, k: int, prior: bool = True) -> np.ndarray:
    """Predictions of the cosine k-NN vote from the first k columns of `nn`; with prior=True each class's votes are
    divided by its training frequency (core.probe_knn)."""
    cls, inv = np.unique(y_tr, return_inverse=True)
    lab = inv[nn[:, :k]]
    counts = np.stack([(lab == j).sum(1) for j in range(len(cls))], axis=1).astype(float)
    if prior:
        counts /= (np.bincount(inv, minlength=len(cls)) / len(inv))[None, :]
    return cls[counts.argmax(1)]


def knn(f_tr, y_tr, f_te, y_te, k: int = 15, prior: bool = True, return_pred: bool = False) -> dict:
    k = min(k, len(f_tr) - 1)
    p = knn_from_neighbours(sorted_neighbours(f_tr, f_te, k), y_tr, k, prior)
    out = {"ba": float(balanced_accuracy_score(y_te, p))}
    if return_pred:
        out["pred"] = p
    return out


def mlp_grouped(f_tr, y_tr, g_tr, f_te, y_te, seed: int, hidden: int = 256, alpha: float = 1e-3,
                balance: bool = True, patience: int = 10, max_epochs: int = 300, tol: float = 1e-4,
                return_model: bool = False) -> dict:
    """run_revision.probe_mlp_grouped with free width and penalty, and optional class-balanced oversampling.

    With hidden=256, alpha=1e-3 and balance=True it draws the same validation units, resample and initialisation as
    probe_mlp_grouped and returns the same balanced accuracy.
    """
    from scripts.run_revision import grouped_val_mask
    a, b = _scale(f_tr, f_te)
    rng = np.random.default_rng(seed)
    vmask = grouped_val_mask(y_tr, g_tr, rng)
    fit = np.flatnonzero(~vmask)
    idx = fit[_balanced_resample(y_tr[fit], rng)] if balance else rng.permutation(fit)
    clf = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, random_state=seed)
    classes = np.unique(y_tr)
    av, yv = a[vmask], y_tr[vmask]
    best, stall, state, ep = -np.inf, 0, None, 0
    for ep in range(1, max_epochs + 1):
        clf.partial_fit(a[idx], y_tr[idx], classes=classes)
        sc = balanced_accuracy_score(yv, clf.predict(av)) if len(yv) else -clf.loss_
        if sc > best + tol:
            best, stall = sc, 0
            state = ([w.copy() for w in clf.coefs_], [c.copy() for c in clf.intercepts_])
        else:
            stall += 1
            if stall >= patience:
                break
    clf.coefs_, clf.intercepts_ = state
    out = {"ba": float(balanced_accuracy_score(y_te, clf.predict(b))), "epochs": ep}
    if return_model:
        out["model"], out["test_input"] = clf, b
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Class-balanced subsets and weights
# ----------------------------------------------------------------------------------------------------------------------
def balanced_subset(y: np.ndarray, g: np.ndarray, rng) -> tuple[np.ndarray, str]:
    """Positions of a class-balanced subset: every class cut to the smallest class's image count.

    If every partition unit carries one class (e.g. the source), whole units are drawn per class until the class
    reaches that count, so no unit is split (counts overshoot by less than one unit). Otherwise (device code,
    impression type and quality tier vary within a unit) images are drawn per class without replacement.
    """
    cls = np.unique(y)
    n_min = min(int((y == c).sum()) for c in cls)
    one_class = all(len(np.unique(y[g == u])) == 1 for u in np.unique(g))
    take = []
    if one_class:
        for c in cls:
            units = rng.permutation(np.unique(g[y == c]))
            n = 0
            for u in units:
                if n >= n_min:
                    break
                rows = np.flatnonzero((g == u) & (y == c))
                take.append(rows)
                n += len(rows)
        mode = "units"
    else:
        for c in cls:
            take.append(rng.choice(np.flatnonzero(y == c), n_min, replace=False))
        mode = "images"
    return np.sort(np.concatenate(take)), mode


def random_subset(y: np.ndarray, g: np.ndarray, n: int, mode: str, rng) -> np.ndarray:
    """Positions of a random subset of about n rows that ignores the classes: the size control of balanced_subset.

    With mode "units", whole partition units are drawn in random order until n rows are reached (overshoot below one
    unit); with mode "images", n rows are drawn without replacement.
    """
    if mode == "units":
        take, k = [], 0
        for u in rng.permutation(np.unique(g)):
            if k >= n:
                break
            rows = np.flatnonzero(g == u)
            take.append(rows)
            k += len(rows)
        return np.sort(np.concatenate(take))
    return np.sort(rng.choice(len(y), min(n, len(y)), replace=False))


def class_counts(y: np.ndarray) -> dict:
    cls, n = np.unique(y, return_counts=True)
    return {str(c): int(k) for c, k in zip(cls, n)}


def equal_class_weights(y: np.ndarray) -> np.ndarray:
    """Row weights (sum 1) that give every class the same total weight."""
    cls, inv, n = np.unique(y, return_inverse=True, return_counts=True)
    w = 1.0 / (len(cls) * n[inv])
    return w / w.sum()


class WeightedLeace(Leace):
    """LEACE fitted on weighted rows: the weighted cross-covariance of the edited rows with z is zero.

    With equal weights it equals core.Leace; the algebra after the moment estimates is that of core.Leace.
    """

    def fit(self, x: np.ndarray, z: np.ndarray, w: np.ndarray | None = None) -> "WeightedLeace":
        w = np.full(len(x), 1.0 / len(x)) if w is None else np.asarray(w, float) / np.sum(w)
        self.mu = w @ x
        xc = x - self.mu
        zc = z - w @ z
        sxx = (xc * w[:, None]).T @ xc
        sxz = (xc * w[:, None]).T @ zc
        ev, v = np.linalg.eigh(sxx)
        keep = ev > self.rtol * ev.max()
        v, ev = v[:, keep], ev[keep]
        self.w_whiten = (v / np.sqrt(ev)) @ v.T
        self.w_unwhiten = (v * np.sqrt(ev)) @ v.T
        a = self.w_whiten @ sxz
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        u = u[:, s > 1e-8 * max(s.max(), EPS)]
        self.rank = u.shape[1]
        self.left = self.w_unwhiten @ u
        self.right = u.T @ self.w_whiten
        return self


def max_cross_cov(xe: np.ndarray, z: np.ndarray, w: np.ndarray | None = None) -> float:
    """Largest absolute entry of the (optionally weighted) cross-covariance of xe with z."""
    w = np.full(len(xe), 1.0 / len(xe)) if w is None else np.asarray(w, float) / np.sum(w)
    xc = xe - w @ xe
    zc = z - w @ z
    return float(np.abs((xc * w[:, None]).T @ zc).max())


# ----------------------------------------------------------------------------------------------------------------------
# Grouped cross-validation on the attacker's own rows
# ----------------------------------------------------------------------------------------------------------------------
def grouped_folds(y: np.ndarray, g: np.ndarray, n_folds: int = 3, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified grouped folds over partition units (shuffled, as in run_revision2._choose_c); empty if there are
    fewer units than folds. A class with fewer units than folds is missing from some training folds."""
    if len(np.unique(g)) < n_folds:
        return []
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # "the least populated class has only k members"
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), y, g))


def select(scores: dict, default):
    """Grid value with the highest mean CV score; ties go to the default, then to the first grid value."""
    best = max(scores.values())
    cands = [v for v, s in scores.items() if s >= best - 1e-12]
    return default if default in cands else cands[0]


def per_class_recall(y_true: np.ndarray, pred: np.ndarray) -> dict:
    return {str(c): float(np.mean(pred[y_true == c] == c)) for c in np.unique(y_true)}
