"""
evaluate.py
===========
Evaluation of the LSTM Autoencoder on the DTU labelled dataset.

Primary metric : ROC-AUC (Hypothesis H7 target: > 0.79)
Secondary      : PR-AUC, F1, Precision, Recall at threshold
Baseline       : Olesen et al. (2023) ROC-AUC = 0.79

Note on class imbalance
-----------------------
The DTU dataset contains 521 trajectories of which only 25 (4.8 %) are
anomalous (ratio 1:19).  Accuracy is therefore meaningless and is NOT
reported.  All metrics are threshold-independent where possible (AUC) or
explicitly computed at the calibrated threshold.

References
----------
Olesen et al. (2023) JMSE 11(11), 2085  – baseline and evaluation protocol
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from model import LSTMAutoencoder


BASELINE_AUC = 0.79   # Olesen et al. (2023)


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def compute_scores(
    model: LSTMAutoencoder,
    X: np.ndarray,
    masks: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """
    Compute per-trajectory anomaly scores for an arbitrary split.

    Returns
    -------
    scores : (N,) float32 reconstruction error (higher = more anomalous)
    """
    model.eval()
    X_t = torch.tensor(X,     dtype=torch.float32).to(device)
    M_t = torch.tensor(masks, dtype=torch.bool).to(device)
    with torch.no_grad():
        scores = model.anomaly_score(X_t, M_t).cpu().numpy()
    return scores


def compute_feature_errors(
    model: LSTMAutoencoder,
    X: np.ndarray,
    masks: np.ndarray,
    feature_names: list[str] | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """
    Per-feature reconstruction error – used as input to SHAP for H8.

    Returns
    -------
    dict mapping feature name → (N,) array of mean squared errors
    """
    model.eval()
    X_t = torch.tensor(X,     dtype=torch.float32).to(device)
    M_t = torch.tensor(masks, dtype=torch.bool).to(device)
    with torch.no_grad():
        errs = model.feature_reconstruction_error(X_t, M_t).cpu().numpy()

    d = errs.shape[1]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(d)]
    return {name: errs[:, i] for i, name in enumerate(feature_names)}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    verbose: bool = True,
) -> dict:
    """
    Compute a full set of evaluation metrics.

    Parameters
    ----------
    scores    : (N,) continuous anomaly scores
    y_true    : (N,) int – 0 = normal, 1 = anomaly
    threshold : decision boundary; score > threshold → predicted anomaly
    verbose   : print a formatted summary

    Returns
    -------
    dict with keys:
        roc_auc, pr_auc, f1, precision, recall,
        tp, fp, tn, fn, threshold, n_anomalies, n_normal,
        beats_baseline (bool)
    """
    y_pred = (scores > threshold).astype(int)

    roc_auc = roc_auc_score(y_true, scores)
    pr_auc  = average_precision_score(y_true, scores)

    # Handle edge case: no positives predicted
    f1  = f1_score(y_true, y_pred, zero_division=0)
    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    results = dict(
        roc_auc       = roc_auc,
        pr_auc        = pr_auc,
        f1            = f1,
        precision     = pre,
        recall        = rec,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        threshold     = threshold,
        n_anomalies   = int(y_true.sum()),
        n_normal      = int((1 - y_true).sum()),
        beats_baseline= roc_auc > BASELINE_AUC,
    )

    if verbose:
        _print_results(results)

    return results


def _print_results(r: dict) -> None:
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  Evaluation on DTU dataset (N={r['n_normal']+r['n_anomalies']})")
    print(sep)
    print(f"  ROC-AUC  : {r['roc_auc']:.4f}   "
          f"{'✓ beats baseline (0.79)' if r['beats_baseline'] else '✗ below baseline (0.79)'}")
    print(f"  PR-AUC   : {r['pr_auc']:.4f}")
    print(f"  F1       : {r['f1']:.4f}   "
          f"Precision: {r['precision']:.4f}   Recall: {r['recall']:.4f}")
    print(f"  TP={r['tp']}  FP={r['fp']}  TN={r['tn']}  FN={r['fn']}")
    print(sep)


# ---------------------------------------------------------------------------
# Curve data (for plots / paper figures)
# ---------------------------------------------------------------------------

def roc_curve_data(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return FPR, TPR, thresholds for a ROC curve plot."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}


def pr_curve_data(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return Precision, Recall, thresholds for a PR curve plot."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return {"precision": precision, "recall": recall, "thresholds": thresholds}


def find_best_f1_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    """
    Scan thresholds and return the one maximising F1.
    Useful for reporting the upper-bound performance independently of the
    calibrated threshold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # Avoid division by zero
    denom = precision + recall
    f1s   = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    best  = np.argmax(f1s[:-1])          # last element has no threshold
    return float(thresholds[best]), float(f1s[best])


# ---------------------------------------------------------------------------
# Convenience: full evaluation pipeline
# ---------------------------------------------------------------------------

def full_evaluation(
    model: LSTMAutoencoder,
    X_dtu: np.ndarray,
    masks_dtu: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    feature_names: list[str] | None = None,
    device: str = "cpu",
) -> dict:
    """
    One-call evaluation:
        1. Compute scores
        2. Evaluate all metrics
        3. Find best-F1 threshold
        4. Return everything including per-feature errors

    Returns a results dict with an additional key 'feature_errors'.
    """
    scores = compute_scores(model, X_dtu, masks_dtu, device=device)
    results = evaluate(scores, y_true, threshold)

    best_thr, best_f1 = find_best_f1_threshold(scores, y_true)
    print(f"  Best-F1 threshold: {best_thr:.5f}  →  F1={best_f1:.4f}")

    feat_errs = compute_feature_errors(
        model, X_dtu, masks_dtu, feature_names, device
    )
    results["scores"]         = scores
    results["feature_errors"] = feat_errs
    results["best_f1_threshold"] = best_thr
    results["best_f1"]           = best_f1
    return results
