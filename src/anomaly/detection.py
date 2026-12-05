"""Prediction-residual anomaly detection with percentile, statistical, adaptive rolling, and hysteresis strategies."""

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


THRESHOLD_METHODS = [
    "Percentile",
    "Statistical Rolling",
    "Adaptive Rolling (EWMA)",
    "Hysteresis Stabilization",
    "Ensemble Rule",
]


@dataclass
class DetectionConfig:
    """Configurable anomaly detection strategy and sensitivity parameters."""

    method: str = "Statistical Rolling"
    percentile: float = 95.0
    k_sigma: float = 2.5
    rolling_window: int = 30
    ewma_alpha: float = 0.08
    hysteresis_low_ratio: float = 0.55
    hysteresis_smooth_window: int = 3
    residual_mode: str = "max"  # 'max', 'packets', or 'bytes'

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DetectionResult:
    """Outputs of residual-based anomaly detection."""

    residual_packets: np.ndarray
    residual_bytes: np.ndarray
    residual_combined: np.ndarray
    threshold_series: np.ndarray
    predicted_anomalies: np.ndarray
    method: str
    summary_threshold: float


def compute_residuals(y_actual: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-target absolute residuals and dual-target max residual (Eq. 4)."""
    actual = np.asarray(y_actual, dtype=np.float32)
    pred = np.asarray(y_pred, dtype=np.float32)
    if actual.shape != pred.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {actual.shape} and {pred.shape}")

    res_pkt = np.abs(actual[:, 0] - pred[:, 0])
    res_byt = np.abs(actual[:, 1] - pred[:, 1])
    res_max = np.maximum(res_pkt, res_byt)
    return res_pkt, res_byt, res_max


def _select_residual(
    res_pkt: np.ndarray, res_byt: np.ndarray, res_max: np.ndarray, mode: str
) -> np.ndarray:
    m = (mode or "max").strip().lower()
    if m == "packets":
        return res_pkt
    if m == "bytes":
        return res_byt
    return res_max


def _percentile_detect(
    residuals: np.ndarray,
    percentile: float,
    baseline_residuals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ref = baseline_residuals if baseline_residuals is not None and len(baseline_residuals) > 0 else residuals
    tau = float(np.percentile(ref, np.clip(percentile, 50.0, 99.9)))
    thresh = np.full(len(residuals), tau, dtype=np.float32)
    preds = (residuals > thresh).astype(np.int64)
    return preds, thresh


def _statistical_rolling_detect(
    residuals: np.ndarray,
    k_sigma: float,
    window: int,
    baseline_residuals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(residuals)
    w = max(5, int(window))

    if baseline_residuals is not None and len(baseline_residuals) >= 5:
        base_mu = float(np.mean(baseline_residuals))
        base_sd = max(float(np.std(baseline_residuals)), 1e-5)
    else:
        base_mu = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - base_mu)))
        base_sd = max(1.4826 * mad, 1e-5)

    # Causal rolling statistics shifted by 1 so current anomaly doesn't immediately inflate its own bar
    s = pd.Series(residuals)
    roll_mu = s.rolling(window=w, min_periods=5).mean().shift(1).fillna(base_mu).to_numpy(dtype=np.float32)
    roll_sd = (
        s.rolling(window=w, min_periods=5)
        .std(ddof=0)
        .shift(1)
        .fillna(base_sd)
        .clip(lower=1e-5)
        .to_numpy(dtype=np.float32)
    )
    # Blend with clean baseline to remain sensitive during prolonged attacks
    eff_mu = 0.65 * base_mu + 0.35 * roll_mu
    eff_sd = 0.65 * base_sd + 0.35 * roll_sd
    thresh = (eff_mu + float(k_sigma) * eff_sd).astype(np.float32)
    preds = (residuals > thresh).astype(np.int64)
    return preds, thresh


def _adaptive_rolling_detect(
    residuals: np.ndarray,
    k_sigma: float,
    alpha: float,
    baseline_residuals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(residuals)
    a = float(np.clip(alpha, 0.01, 0.5))
    if baseline_residuals is not None and len(baseline_residuals) >= 5:
        mu = float(np.mean(baseline_residuals))
        var = max(float(np.var(baseline_residuals)), 1e-8)
    else:
        mu = float(np.median(residuals))
        var = max(float(np.var(residuals[: max(5, n // 4)])), 1e-8)

    thresh = np.empty(n, dtype=np.float32)
    preds = np.zeros(n, dtype=np.int64)

    for i in range(n):
        sd = max(float(np.sqrt(var)), 1e-5)
        tau = mu + float(k_sigma) * sd
        thresh[i] = tau
        is_anom = residuals[i] > tau
        preds[i] = 1 if is_anom else 0
        # Adapt gently on normal points, very slowly on flagged anomalies to resist drift poisoning
        eff_a = a * (0.15 if is_anom else 1.0)
        diff = float(residuals[i]) - mu
        mu = mu + eff_a * diff
        var = (1.0 - eff_a) * var + eff_a * (diff * diff)

    return preds, thresh


def _hysteresis_detect(
    residuals: np.ndarray,
    k_sigma: float,
    low_ratio: float,
    smooth_window: int,
    rolling_window: int,
    baseline_residuals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    _, high_thresh = _statistical_rolling_detect(
        residuals, k_sigma=k_sigma, window=rolling_window, baseline_residuals=baseline_residuals
    )
    low_k = max(0.3, float(k_sigma) * float(np.clip(low_ratio, 0.2, 0.9)))
    _, low_thresh = _statistical_rolling_detect(
        residuals, k_sigma=low_k, window=rolling_window, baseline_residuals=baseline_residuals
    )

    sw = max(1, int(smooth_window))
    smoothed = pd.Series(residuals).rolling(window=sw, min_periods=1).mean().to_numpy(dtype=np.float32)

    preds = np.zeros(len(residuals), dtype=np.int64)
    active = False
    for i in range(len(residuals)):
        if not active:
            if smoothed[i] > high_thresh[i] or residuals[i] > high_thresh[i] * 1.15:
                active = True
        else:
            if smoothed[i] < low_thresh[i]:
                active = False
        preds[i] = 1 if active else 0

    return preds, high_thresh


def detect_anomalies(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    config: DetectionConfig,
    baseline_residuals: Optional[np.ndarray] = None,
) -> DetectionResult:
    """Compute prediction residuals and apply the selected thresholding strategy."""
    res_pkt, res_byt, res_max = compute_residuals(y_actual, y_pred)
    target_res = _select_residual(res_pkt, res_byt, res_max, config.residual_mode)

    m = config.method.strip().lower()
    if m == "percentile":
        preds, thresh = _percentile_detect(target_res, config.percentile, baseline_residuals)
    elif m in {"statistical", "statistical rolling"}:
        preds, thresh = _statistical_rolling_detect(
            target_res, config.k_sigma, config.rolling_window, baseline_residuals
        )
    elif m in {"adaptive", "adaptive rolling", "adaptive rolling (ewma)"}:
        preds, thresh = _adaptive_rolling_detect(
            target_res, config.k_sigma, config.ewma_alpha, baseline_residuals
        )
    elif m in {"hysteresis", "hysteresis stabilization"}:
        preds, thresh = _hysteresis_detect(
            target_res,
            config.k_sigma,
            config.hysteresis_low_ratio,
            config.hysteresis_smooth_window,
            config.rolling_window,
            baseline_residuals,
        )
    elif m in {"ensemble", "ensemble rule"}:
        p1, t1 = _percentile_detect(target_res, config.percentile, baseline_residuals)
        p2, t2 = _statistical_rolling_detect(
            target_res, config.k_sigma, config.rolling_window, baseline_residuals
        )
        p3, t3 = _hysteresis_detect(
            target_res,
            config.k_sigma,
            config.hysteresis_low_ratio,
            config.hysteresis_smooth_window,
            config.rolling_window,
            baseline_residuals,
        )
        votes = p1 + p2 + p3
        preds = (votes >= 2).astype(np.int64)
        thresh = np.median(np.vstack([t1, t2, t3]), axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported thresholding method '{config.method}'. Choose from {THRESHOLD_METHODS}.")

    return DetectionResult(
        residual_packets=res_pkt,
        residual_bytes=res_byt,
        residual_combined=target_res,
        threshold_series=thresh,
        predicted_anomalies=preds,
        method=config.method,
        summary_threshold=float(np.mean(thresh)) if len(thresh) > 0 else 0.0,
    )


def optimize_threshold_f1(residuals: np.ndarray, y_true: np.ndarray, n_grid: int = 120) -> Tuple[float, float]:
    """Find threshold maximizing F1-score on a labeled calibration partition (Algorithm 1 line 36)."""
    if len(residuals) == 0 or len(np.unique(y_true)) < 2:
        return float(np.percentile(residuals, 95.0)) if len(residuals) else 0.0, 0.0

    lo, hi = float(np.min(residuals)), float(np.max(residuals))
    if hi <= lo:
        return lo, 0.0

    best_tau = lo
    best_f1 = -1.0
    for tau in np.linspace(lo, hi, n_grid):
        preds = (residuals > tau).astype(np.int64)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        denom = (2 * tp + fp + fn)
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return best_tau, float(best_f1)
