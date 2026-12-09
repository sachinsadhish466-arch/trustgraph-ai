"""Comprehensive ML classification, calibration, capacity-constrained, and promotion gate metrics."""

from typing import Any
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    capacity_fraction: float = 0.18,
) -> dict[str, Any]:
    """Compute all required evaluation metrics on a holdout dataset."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0
    brier = float(brier_score_loss(y_true, y_prob))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Precision@K and Recall at fixed investigation capacity (top K highest-risk alerts)
    k = max(1, int(len(y_true) * capacity_fraction))
    top_idx = np.argsort(-y_prob)[:k]
    precision_at_k = float(np.mean(y_true[top_idx])) if k > 0 else 0.0
    total_positives = int(np.sum(y_true))
    recall_at_capacity = float(np.sum(y_true[top_idx]) / total_positives) if total_positives > 0 else 0.0

    try:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="uniform")
        calib_bins = [
            {"mean_predicted": round(float(mp), 4), "fraction_positive": round(float(ft), 4)}
            for mp, ft in zip(prob_pred, prob_true)
        ]
    except Exception:
        calib_bins = []

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision_at_k": round(precision_at_k, 4),
        "recall_at_capacity": round(recall_at_capacity, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "calibration_curve": calib_bins,
        "support": {"total": int(len(y_true)), "positives": total_positives},
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    min_thresh: float = 0.20,
) -> float:
    """Tune classification threshold strictly on validation data (never test data)."""
    best_thresh = 0.5
    best_score = -1.0
    n_steps = max(11, int(round((0.85 - min_thresh) * 100)) + 1)
    for thresh in np.linspace(min_thresh, 0.85, n_steps):
        y_pred = (y_val_prob >= thresh).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        acc = accuracy_score(y_val, y_pred)
        # Prioritize balanced F1 + accuracy without sacrificing recall
        score = 0.65 * f1 + 0.35 * acc
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def check_promotion_gate(metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    """Enforce mandatory >85% accuracy and >=80% precision/recall/F1 acceptance gate."""
    reasons: list[str] = []
    if metrics.get("accuracy", 0.0) <= 0.85:
        reasons.append(f"Accuracy {metrics.get('accuracy')} does not exceed 0.85")
    if metrics.get("precision", 0.0) < 0.80:
        reasons.append(f"Precision {metrics.get('precision')} is below 0.80")
    if metrics.get("recall", 0.0) < 0.80:
        reasons.append(f"Recall {metrics.get('recall')} is below 0.80")
    if metrics.get("f1_score", 0.0) < 0.80:
        reasons.append(f"F1-score {metrics.get('f1_score')} is below 0.80")
    return len(reasons) == 0, reasons
