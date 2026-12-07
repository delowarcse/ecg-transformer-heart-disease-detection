"""Evaluation metrics for multi-label ECG classification, with uncertainty.

* AUROC per class and macro-averaged: the standard PTB-XL benchmark metric
* AUPRC per class: more informative than AUROC for the rarer classes (HYP is ~12%)
* F1 per class at a threshold tuned on the validation fold (never on test)
* Expected calibration error: whether a predicted 0.8 means "80% of such ECGs are positive"
* Bootstrap confidence intervals over test records and a paired bootstrap between models
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def macro_auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1])]))


def per_class_auroc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1])])


def per_class_auprc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.array([average_precision_score(y[:, c], p[:, c]) for c in range(y.shape[1])])


def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> np.ndarray:
    """Per-class threshold maximising F1 on validation predictions."""
    out = np.empty(y_val.shape[1])
    for c in range(y_val.shape[1]):
        order = np.argsort(-p_val[:, c])
        ys, ps = y_val[order, c], p_val[order, c]
        tp = np.cumsum(ys)
        fp = np.cumsum(1 - ys)
        f1 = 2 * tp / (tp + fp + ys.sum())
        out[c] = ps[int(np.argmax(f1))]
    return out


def f1_at(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    pred = p >= thr
    tp = (pred & (y == 1)).sum(0)
    fp = (pred & (y == 0)).sum(0)
    fn = (~pred & (y == 1)).sum(0)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """ECE pooled over all classes: |accuracy - confidence| per probability bin, weighted."""
    yf, pf = y.ravel(), p.ravel()
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(pf, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            ece += m.mean() * abs(yf[m].mean() - pf[m].mean())
    return float(ece)


def bootstrap_auroc(
    y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap distribution of per-class AUROC (n_boot, classes) and of macro AUROC (n_boot,)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    per = np.empty((n_boot, y.shape[1]))
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        for c in range(y.shape[1]):
            # A resample without both labels is vanishingly rare at PTB-XL sizes; skip-safe anyway.
            per[i, c] = roc_auc_score(yb[:, c], pb[:, c]) if 0 < yb[:, c].sum() < n else np.nan
    return per, np.nanmean(per, axis=1)


def paired_bootstrap_auroc(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, tuple[float, float]]:
    """Macro-AUROC difference a - b, two-sided p-value, and its 95% CI (same resamples)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    obs = macro_auroc(y, pa) - macro_auroc(y, pb)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = macro_auroc(y[idx], pa[idx]) - macro_auroc(y[idx], pb[idx])
    p = (np.sum(np.abs(deltas - obs) >= abs(obs)) + 1) / (n_boot + 1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(obs), float(p), (float(lo), float(hi))
