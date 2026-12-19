"""Evaluation metrics aligned with the maintenance decision (see docs/01_problem_brief.md)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score, roc_auc_score)


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (lower is better). Late predictions (pred > true) are
    penalised more heavily than early ones: exp(d/10)-1 vs exp(-d/13)-1."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def regression_report(y_true, y_pred, low_rul: int = 30) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    low = y_true <= low_rul
    out = {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(err.mean()),                       # >0 means over-estimating life (risky)
        "nasa_score": nasa_score(y_true, y_pred),
        "share_late": float((err > 0).mean()),
        f"rmse_rul_le_{low_rul}": float(np.sqrt(np.mean(err[low] ** 2))) if low.any() else None,
        f"n_rul_le_{low_rul}": int(low.sum()),
    }
    return out


def classification_report(y_true, proba, threshold: float = 0.5) -> dict:
    y_true, proba = np.asarray(y_true, int), np.asarray(proba, float)
    pred = (proba >= threshold).astype(int)
    both = len(np.unique(y_true)) > 1
    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, proba)) if both else None,
        "roc_auc": float(roc_auc_score(y_true, proba)) if both else None,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": threshold,
    }
