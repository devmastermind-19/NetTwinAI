"""Forecasting and anomaly detection evaluation metrics and paper benchmark comparisons."""

from src.evaluation.metrics import (
    compute_regression_metrics,
    compute_dual_target_forecasting_metrics,
    compute_anomaly_detection_metrics,
    compute_per_attack_detection_rates,
)
from src.evaluation.paper_benchmarks import (
    PAPER_FORECASTING_BENCHMARKS,
    PAPER_ANOMALY_BENCHMARKS,
    check_paper_comparability,
    build_forecasting_comparison_df,
    build_anomaly_comparison_df,
    compute_improvement_over_persistence,
)

__all__ = [
    "compute_regression_metrics",
    "compute_dual_target_forecasting_metrics",
    "compute_anomaly_detection_metrics",
    "compute_per_attack_detection_rates",
    "PAPER_FORECASTING_BENCHMARKS",
    "PAPER_ANOMALY_BENCHMARKS",
    "check_paper_comparability",
    "build_forecasting_comparison_df",
    "build_anomaly_comparison_df",
    "compute_improvement_over_persistence",
]
