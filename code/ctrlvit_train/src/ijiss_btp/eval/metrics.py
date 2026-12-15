"""Excerpt of src/ijiss_btp/eval/metrics.py (source repository commit 75b1a86): only the functions the control-encoder
training script imports (compute_eer), copied verbatim. The full module belongs to a separate,
unpublished project and is not part of this repository."""
from __future__ import annotations

import numpy as np


def compute_eer(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
) -> tuple[float, float]:
    """Calculates Equal Error Rate (EER) and operating threshold using exact ROC linear interpolation.

    Evaluates False Match Rate (FMR) and False Non-Match Rate (FNMR) across sorted unique
    score thresholds and linearly interpolates the exact crossing point on the ROC curve.

    Parameters
    ----------
    genuine_scores : np.ndarray
        Similarity scores of authentic mated pairs (higher = more similar).
    impostor_scores : np.ndarray
        Similarity scores of impostor non-mated pairs.

    Returns
    -------
    tuple[float, float]
        (EER, threshold)
    """
    genuine = np.sort(np.asarray(genuine_scores, dtype=np.float64))
    impostor = np.sort(np.asarray(impostor_scores, dtype=np.float64))

    if len(genuine) == 0 or len(impostor) == 0:
        return 0.5, 0.0
    # Strict separation shortcuts only (non-strict cases require tie handling)
    if genuine.min() > impostor.max():
        return 0.0, float((genuine.min() + impostor.max()) / 2.0)
    if genuine.max() < impostor.min():
        return 1.0, float((genuine.max() + impostor.min()) / 2.0)

    all_scores = np.unique(np.concatenate([genuine, impostor]))
    if len(all_scores) == 1:
        return 0.5, float(all_scores[0])

    thresholds = np.concatenate([
        [all_scores[0] - 1e-6],
        all_scores,
        [all_scores[-1] + 1e-6],
    ])

    fnmr = np.searchsorted(genuine, thresholds, side="left") / len(genuine)
    fmr = (len(impostor) - np.searchsorted(impostor, thresholds, side="left")) / len(impostor)

    diff = fmr - fnmr
    idx = np.where(diff <= 0)[0]
    if len(idx) == 0:
        return float(fmr[-1]), float(thresholds[-1])
    i = idx[0]
    if i == 0:
        return float(fnmr[0]), float(thresholds[0])

    d1 = diff[i - 1]
    d2 = diff[i]
    alpha = d1 / (d1 - d2) if d1 != d2 else 0.0

    eer = (1.0 - alpha) * fnmr[i - 1] + alpha * fnmr[i]
    opt_thresh = (1.0 - alpha) * thresholds[i - 1] + alpha * thresholds[i]
    return float(eer), float(opt_thresh)

