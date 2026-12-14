"""Metrics suited to rare-event detection. Accuracy is deliberately not reported."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 (chosen on VALIDATION data only)."""
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])]) if len(t) else 0.5


def at_budget(y: np.ndarray, scores: np.ndarray, budget: float) -> dict:
    """Precision/recall if investigators review only the top `budget` fraction."""
    k = max(1, int(len(scores) * budget))
    top = np.argsort(-scores)[:k]
    hits = y[top].sum()
    return {"precision": float(hits / k), "recall": float(hits / max(1, y.sum())), "k": k}


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float, budget: float = 0.002) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    b = at_budget(y, scores, budget)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "base_rate": float(y.mean()),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        f"precision_at_{budget:g}": b["precision"],
        f"recall_at_{budget:g}": b["recall"],
    }
