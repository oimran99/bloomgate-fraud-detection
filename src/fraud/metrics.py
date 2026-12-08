"""Evaluation metrics shared by every experiment, incl. the Fourkiotis & Tsadiras CPI."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)

CPI_WEIGHTS = {"recall": 0.30, "precision": 0.20, "mcc": 0.20, "f1": 0.15, "roc_auc": 0.10, "g_mean": 0.05}


def best_f1_threshold(y_true, prob, grid=None) -> float:
    """F1-optimal threshold. Always call on *training* (OOF) scores, never on the test fold."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    y_true = np.asarray(y_true)
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y_true, prob >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def evaluate(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = recall_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    m = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": rec,
        "specificity": spec,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0,
        "roc_auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "g_mean": float(np.sqrt(rec * spec)),
        "type_I_error": fp / (fp + tn) if (fp + tn) else 0.0,   # false-positive rate
        "type_II_error": fn / (fn + tp) if (fn + tp) else 0.0,  # false-negative rate
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    m["cpi"] = cpi(m)
    return m


def cpi(m: dict) -> float:
    return float(sum(w * m[k] for k, w in CPI_WEIGHTS.items()))


REPORT_COLS = ["cpi", "f1", "roc_auc", "pr_auc", "precision", "recall", "specificity", "accuracy",
               "mcc", "g_mean", "type_I_error", "type_II_error"]
