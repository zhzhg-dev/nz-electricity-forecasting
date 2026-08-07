"""Metrics for forecasting and imbalanced classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def demand_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute robust demand forecast metrics."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.maximum(np.abs(actual) + np.abs(predicted), 1e-9)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "smape_pct": float(np.mean(2 * np.abs(predicted - actual) / denominator) * 100),
        "r2": float(r2_score(actual, predicted)),
    }


def spike_metrics(actual: np.ndarray, probability: np.ndarray, cutoff: float = 0.5) -> dict:
    """Compute imbalance-aware spike metrics and confusion counts."""
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    predicted = (probability >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)),
        "pr_auc": float(average_precision_score(actual, probability)),
        "prevalence": float(actual.mean()),
        "threshold": float(cutoff),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
