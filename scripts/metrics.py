"""Detection metrics. Scores: higher = more likely bona fide."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(labels, scores) -> tuple[float, float]:
    """Equal error rate and its threshold (labels: 1 bona fide, 0 spoof)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    # linear interpolation between the two neighbouring operating points
    j = min(i + 1, len(fpr) - 1)
    d1, d2 = fnr[i] - fpr[i], fnr[j] - fpr[j]
    w = 0.0 if d1 == d2 else d1 / (d1 - d2)
    w = float(np.clip(w, 0.0, 1.0))
    e = (fpr[i] + w * (fpr[j] - fpr[i]) + fnr[i] + w * (fnr[j] - fnr[i])) / 2.0
    return float(e), float(thr[i])


def auc(labels, scores) -> float:
    return float(roc_auc_score(labels, scores))


def spoof_detection_at_fpr(labels, scores, max_fpr: float) -> float:
    """Share of spoofs rejected when at most max_fpr of bona fide trials are rejected."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    bona = np.sort(scores[labels == 1])
    thr = np.quantile(bona, max_fpr, method="lower")  # reject scores below thr
    return float(np.mean(scores[labels == 0] < thr))


def error_rates_at(labels, scores, thr: float) -> tuple[float, float]:
    """(bona fide rejection rate, spoof acceptance rate) at a fixed threshold."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    return float(np.mean(scores[labels == 1] < thr)), float(np.mean(scores[labels == 0] >= thr))
