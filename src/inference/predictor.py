"""Unseen network traffic inference without retraining."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.anomaly.detection import (
    DetectionConfig,
    DetectionResult,
    detect_anomalies,
    optimize_threshold_f1,
)
from src.data.loader import build_target_dataframe
from src.data.preprocessing import PreprocessingConfig, transform_for_inference
from src.data.schema import ColumnMapping, suggest_column_mapping
from src.evaluation.metrics import (
    compute_anomaly_detection_metrics,
    compute_dual_target_forecasting_metrics,
    compute_per_attack_detection_rates,
)
from src.models.trainer import load_trained_bundle, predict_with_model


@dataclass
class InferenceOutput:
    """Results from running a saved model bundle on unseen traffic data."""

    model_name: str
    bundle_id: str
    timestamps: np.ndarray
    y_actual: np.ndarray
    y_pred: np.ndarray
    detection: DetectionResult
    forecasting_metrics: Dict[str, Dict[str, Optional[float]]]
    anomaly_metrics: Optional[Dict[str, Optional[float]]]
    per_attack_rates: Optional[Dict[str, Dict[str, float]]]
    gt_anomaly: Optional[np.ndarray]
    attack_labels: Optional[np.ndarray]
    formulation_note: str
    is_exact_tcp_udp: bool
    aligned_warnings: List[str]
    optimized_threshold_used: Optional[float] = None


def run_unseen_inference(
    df_new: pd.DataFrame,
    bundle_dir: Union[str, Path],
    detection_config: DetectionConfig,
    mapping: Optional[ColumnMapping] = None,
    calibrate_threshold_on_holdout: bool = False,
) -> InferenceOutput:
    """Apply a persisted Digital Twin model and scalers to unseen CSV data without retraining."""
    bundle_path = Path(bundle_dir)
    (
        model_obj,
        model_name,
        model_type,
        prep_cfg,
        feat_scaler,
        tgt_scaler,
        tab_scaler,
        _meta,
    ) = load_trained_bundle(bundle_path)

    eff_mapping = mapping if mapping is not None else suggest_column_mapping(df_new)
    target_res = build_target_dataframe(df_new, eff_mapping)

    aligned_warnings: List[str] = []
    missing_aux = [c for c in prep_cfg.feature_columns if c not in target_res.df.columns]
    if missing_aux:
        aligned_warnings.append(
            f"Unseen dataset lacked {len(missing_aux)} auxiliary feature(s) {missing_aux}; "
            "zero-padded during feature alignment."
        )
    if not target_res.is_exact_tcp_udp:
        aligned_warnings.append(target_res.formulation_note)

    split_data = transform_for_inference(
        target_res.df,
        prep_cfg,
        feat_scaler,
        tgt_scaler,
        tab_scaler,
        attack_labels_series=target_res.attack_labels_series,
    )

    if len(split_data.y_raw) == 0:
        raise ValueError(
            f"Unseen dataset produced 0 valid windows (requires > {prep_cfg.observation_window + prep_cfg.prediction_horizon} chronological rows)."
        )

    y_pred = predict_with_model(model_obj, model_type, split_data, tgt_scaler)
    detection = detect_anomalies(split_data.y_raw, y_pred, detection_config)

    opt_tau = None
    if (
        calibrate_threshold_on_holdout
        and split_data.gt_anomaly is not None
        and len(np.unique(split_data.gt_anomaly)) == 2
    ):
        # Calibrate on first 25% labeled slice only to avoid tuning on evaluation portion
        cal_n = max(10, int(0.25 * len(split_data.gt_anomaly)))
        if len(np.unique(split_data.gt_anomaly[:cal_n])) == 2:
            opt_tau, _ = optimize_threshold_f1(
                detection.residual_combined[:cal_n], split_data.gt_anomaly[:cal_n]
            )
            detection.threshold_series = np.full_like(detection.residual_combined, opt_tau)
            detection.predicted_anomalies = (detection.residual_combined > opt_tau).astype(np.int64)
            detection.summary_threshold = float(opt_tau)

    f_metrics = compute_dual_target_forecasting_metrics(split_data.y_raw, y_pred)

    anom_metrics = None
    per_attack = None
    if split_data.gt_anomaly is not None:
        anom_metrics = compute_anomaly_detection_metrics(
            split_data.gt_anomaly,
            detection.predicted_anomalies,
            residual_scores=detection.residual_combined,
        )
    if split_data.attack_labels is not None:
        per_attack = compute_per_attack_detection_rates(
            detection.predicted_anomalies, split_data.attack_labels
        )

    return InferenceOutput(
        model_name=model_name,
        bundle_id=bundle_path.name,
        timestamps=split_data.timestamps,
        y_actual=split_data.y_raw,
        y_pred=y_pred,
        detection=detection,
        forecasting_metrics=f_metrics,
        anomaly_metrics=anom_metrics,
        per_attack_rates=per_attack,
        gt_anomaly=split_data.gt_anomaly,
        attack_labels=split_data.attack_labels,
        formulation_note=target_res.formulation_note,
        is_exact_tcp_udp=target_res.is_exact_tcp_udp,
        aligned_warnings=aligned_warnings,
        optimized_threshold_used=opt_tau,
    )
