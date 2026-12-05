"""Forecasting and anomaly detection evaluation metrics with safe edge-case handling."""

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mape_eps: float = 1e-6,
) -> Dict[str, Optional[float]]:
    """Compute RMSE, MAE, MAPE (%), R2, and Directional Accuracy (%) for a 1D target."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(f"Mismatched or empty arrays: {yt.shape} vs {yp.shape}")

    diff = yt - yp
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    valid_mask = np.abs(yt) > mape_eps
    if np.any(valid_mask):
        mape = float(np.mean(np.abs(diff[valid_mask] / yt[valid_mask])) * 100.0)
    else:
        mape = None

    if np.var(yt) > 1e-12 and len(yt) >= 2:
        r2 = float(r2_score(yt, yp))
    else:
        r2 = None

    if len(yt) >= 2:
        dir_true = np.sign(np.diff(yt))
        dir_pred = np.sign(np.diff(yp))
        dir_acc = float(np.mean(dir_true == dir_pred) * 100.0)
    else:
        dir_acc = None

    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "mape": round(mape, 4) if mape is not None else None,
        "r2": round(r2, 6) if r2 is not None else None,
        "directional_accuracy": round(dir_acc, 4) if dir_acc is not None else None,
    }


def compute_dual_target_forecasting_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Evaluate packet and byte targets independently plus overall averages."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 2 or yt.shape != yp.shape:
        raise ValueError(f"Expected matching (N, 2) arrays, got {yt.shape} and {yp.shape}")

    pkt_m = compute_regression_metrics(yt[:, 0], yp[:, 0])
    byt_m = compute_regression_metrics(yt[:, 1], yp[:, 1])

    avg_m: Dict[str, Optional[float]] = {}
    for k in ("rmse", "mae", "mape", "r2", "directional_accuracy"):
        v1, v2 = pkt_m[k], byt_m[k]
        avg_m[k] = round((v1 + v2) / 2.0, 6) if (v1 is not None and v2 is not None) else None

    return {"packets": pkt_m, "bytes": byt_m, "average": avg_m}


def compute_anomaly_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    residual_scores: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute imbalanced-aware anomaly detection metrics with exact temporal alignment."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(f"Mismatched or empty label arrays: {yt.shape} vs {yp.shape}")

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(yt, yp))
    prec = float(precision_score(yt, yp, zero_division=0))
    rec = float(recall_score(yt, yp, zero_division=0))
    f1 = float(f1_score(yt, yp, zero_division=0))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    detection_rate = rec  # TPR == Recall

    roc_auc: Optional[float] = None
    if len(np.unique(yt)) == 2:
        scores = (
            np.asarray(residual_scores, dtype=np.float64).ravel()
            if residual_scores is not None and len(residual_scores) == len(yt)
            else yp.astype(np.float64)
        )
        try:
            roc_auc = round(float(roc_auc_score(yt, scores)), 6)
        except ValueError:
            roc_auc = None

    return {
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": roc_auc,
        "false_positive_rate": round(fpr, 6),
        "detection_rate": round(detection_rate, 6),
        "specificity": round(specificity, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_per_attack_detection_rates(
    y_pred: np.ndarray,
    attack_labels: np.ndarray,
    benign_tokens: Optional[set] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute detection rate (%) and sample counts per attack category (e.g., IoT-23)."""
    if benign_tokens is None:
        benign_tokens = {"benign", "normal", "background", "legitimate", "0"}

    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    labels = np.asarray(attack_labels, dtype=object).ravel()
    if len(yp) != len(labels):
        raise ValueError("y_pred and attack_labels must have identical length.")

    out: Dict[str, Dict[str, float]] = {}
    unique_cats = sorted({str(v).strip() for v in labels})
    for cat in unique_cats:
        if cat.lower() in benign_tokens:
            continue
        mask = np.array([str(v).strip() == cat for v in labels])
        count = int(np.sum(mask))
        if count == 0:
            continue
        detected = int(np.sum(yp[mask] == 1))
        out[cat] = {
            "total": count,
            "detected": detected,
            "detection_rate_pct": round((detected / count) * 100.0, 2),
        }
    return out
