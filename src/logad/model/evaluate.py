"""Metrics for anomaly detection on imbalanced data.

precision - of the blocks we flagged, how many really are anomalies
recall    - of the real anomalies, how many we caught
F1        - harmonic mean of precision and recall
FPR       - false positive rate: share of NORMAL blocks we wrongly flagged.
            This is the alert-fatigue metric for a SOC: even 1% FPR on
            millions of sessions means thousands of false alerts.
PR-AUC    - area under the precision-recall curve. Threshold-independent,
            measures how well the SCORES rank anomalies above normal blocks.
ROC-AUC   - reported for comparison with the literature, but it looks
            optimistic on imbalanced data, so PR-AUC is the main one.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """
    y_true - real labels (0/1)
    y_pred - predicted labels (0/1) at the model's threshold
    scores - anomaly scores (higher = more anomalous), for the AUC metrics
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def format_report(metrics: dict[str, float]) -> str:
    """Human-readable report for the terminal."""
    return "\n".join(
        [
            f"  Precision: {metrics['precision']:.3f}",
            f"  Recall:    {metrics['recall']:.3f}",
            f"  F1:        {metrics['f1']:.3f}",
            f"  FPR:       {metrics['fpr']:.4f}",
            f"  PR-AUC:    {metrics['pr_auc']:.3f}",
            f"  ROC-AUC:   {metrics['roc_auc']:.3f}",
            "  Confusion matrix (rows = real, columns = predicted):",
            "                 normal   anomaly",
            f"    normal   {metrics['tn']:>9,} {metrics['fp']:>9,}",
            f"    anomaly  {metrics['fn']:>9,} {metrics['tp']:>9,}",
        ]
    )
