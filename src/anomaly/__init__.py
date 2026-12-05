"""Synthetic anomaly injection and prediction-residual-based anomaly detection."""

from src.anomaly.injection import (
    ANOMALY_TYPES,
    AnomalyInjectionConfig,
    AnomalyInjectionResult,
    inject_anomalies,
)
from src.anomaly.detection import (
    THRESHOLD_METHODS,
    DetectionConfig,
    DetectionResult,
    compute_residuals,
    detect_anomalies,
    optimize_threshold_f1,
)

__all__ = [
    "ANOMALY_TYPES",
    "AnomalyInjectionConfig",
    "AnomalyInjectionResult",
    "inject_anomalies",
    "THRESHOLD_METHODS",
    "DetectionConfig",
    "DetectionResult",
    "compute_residuals",
    "detect_anomalies",
    "optimize_threshold_f1",
]
