"""Leakage-free chronological splitting, scaling, sequence windowing, and statistical feature engineering."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import MODELS_DIR, TARGET_COLUMNS


@dataclass
class PreprocessingConfig:
    """Reproducible configuration for preprocessing and feature generation."""

    observation_window: int = 24
    prediction_horizon: int = 1
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    scaler_type: str = "minmax"  # 'minmax', 'standard', or 'none'
    rolling_stat_window: int = 10
    feature_columns: List[str] = None
    target_columns: List[str] = None
    target_mode: str = "precomputed"
    is_exact_tcp_udp: bool = True
    formulation_note: str = ""
    dataset_name: str = ""
    dataset_source: str = ""

    def __post_init__(self):
        if self.feature_columns is None:
            self.feature_columns = list(TARGET_COLUMNS)
        if self.target_columns is None:
            self.target_columns = list(TARGET_COLUMNS)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PreprocessingConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class SplitData:
    """Holds aligned sequence, tabular, and raw target arrays for one chronological split."""

    X_seq: np.ndarray        # (N, L, F) scaled
    X_tab: np.ndarray        # (N, F_tab) scaled/unscaled tabular features
    y_scaled: np.ndarray     # (N, 2) scaled targets
    y_raw: np.ndarray        # (N, 2) original unscaled targets
    timestamps: np.ndarray   # (N,) timestamps aligned to targets
    gt_anomaly: Optional[np.ndarray] = None  # (N,) binary ground truth if available
    attack_labels: Optional[np.ndarray] = None  # (N,) string attack labels if available


@dataclass
class PreparedDataset:
    """Complete leakage-free preprocessed dataset bundle."""

    config: PreprocessingConfig
    feature_scaler: Any
    target_scaler: Any
    tab_scaler: Any
    train: SplitData
    val: SplitData
    test: SplitData
    tabular_feature_names: List[str]
    split_indices: Dict[str, Tuple[int, int]]


def _make_scaler(scaler_type: str):
    st_lower = (scaler_type or "minmax").lower()
    if st_lower == "minmax":
        return MinMaxScaler(feature_range=(0.0, 1.0))
    if st_lower == "standard":
        return StandardScaler()
    return None


def compute_causal_tabular_features(
    scaled_features: np.ndarray,
    feature_columns: List[str],
    rolling_window: int = 10,
) -> Tuple[np.ndarray, List[str]]:
    """Compute rolling mean, std, max, min, and last observed value causally per time step."""
    df_feat = pd.DataFrame(scaled_features, columns=feature_columns)
    w = max(2, int(rolling_window))
    blocks = []
    names: List[str] = []

    roll = df_feat.rolling(window=w, min_periods=1)
    r_mean = roll.mean().to_numpy(dtype=np.float32)
    r_std = roll.std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    r_max = roll.max().to_numpy(dtype=np.float32)
    r_min = roll.min().to_numpy(dtype=np.float32)
    r_last = df_feat.to_numpy(dtype=np.float32)
    r_diff = df_feat.diff().fillna(0.0).to_numpy(dtype=np.float32)

    blocks.extend([r_mean, r_std, r_max, r_min, r_last, r_diff])
    for suffix in ("roll_mean", "roll_std", "roll_max", "roll_min", "last", "diff1"):
        for col in feature_columns:
            names.append(f"{col}__{suffix}")

    X_tab = np.hstack(blocks).astype(np.float32)
    return X_tab, names


def build_aligned_windows(
    scaled_features: np.ndarray,
    tabular_features: np.ndarray,
    scaled_targets: np.ndarray,
    raw_targets: np.ndarray,
    timestamps: np.ndarray,
    observation_window: int,
    prediction_horizon: int,
    start_target_idx: int,
    end_target_idx: int,
    gt_anomaly: Optional[np.ndarray] = None,
    attack_labels: Optional[np.ndarray] = None,
) -> SplitData:
    """Create sliding windows X[t-L-H+1 : t-H+1] -> y[t] for target indices in [start, end).

    For horizon H >= 1, input window ends at (t - H), strictly before target index t.
    """
    L = int(observation_window)
    H = max(1, int(prediction_horizon))
    min_valid_t = L + H - 1

    eff_start = max(start_target_idx, min_valid_t)
    eff_end = min(end_target_idx, len(raw_targets))

    if eff_end <= eff_start:
        n_f = scaled_features.shape[1]
        n_tab = tabular_features.shape[1]
        return SplitData(
            X_seq=np.empty((0, L, n_f), dtype=np.float32),
            X_tab=np.empty((0, n_tab), dtype=np.float32),
            y_scaled=np.empty((0, raw_targets.shape[1]), dtype=np.float32),
            y_raw=np.empty((0, raw_targets.shape[1]), dtype=np.float32),
            timestamps=np.empty((0,), dtype=timestamps.dtype),
            gt_anomaly=np.empty((0,), dtype=np.int64) if gt_anomaly is not None else None,
            attack_labels=np.empty((0,), dtype=object) if attack_labels is not None else None,
        )

    indices = np.arange(eff_start, eff_end)
    n_samples = len(indices)
    n_f = scaled_features.shape[1]

    X_seq = np.empty((n_samples, L, n_f), dtype=np.float32)
    X_tab = np.empty((n_samples, tabular_features.shape[1]), dtype=np.float32)

    for idx_pos, t in enumerate(indices):
        win_end = t - H + 1  # exclusive; last observed index is t - H
        win_start = win_end - L
        X_seq[idx_pos] = scaled_features[win_start:win_end]
        X_tab[idx_pos] = tabular_features[t - H]

    y_scaled = scaled_targets[indices].astype(np.float32)
    y_raw = raw_targets[indices].astype(np.float32)
    ts_out = timestamps[indices]
    gt_out = gt_anomaly[indices].astype(np.int64) if gt_anomaly is not None else None
    atk_out = attack_labels[indices] if attack_labels is not None else None

    return SplitData(
        X_seq=X_seq,
        X_tab=X_tab,
        y_scaled=y_scaled,
        y_raw=y_raw,
        timestamps=ts_out,
        gt_anomaly=gt_out,
        attack_labels=atk_out,
    )


def prepare_dataset(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    attack_labels_series: Optional[pd.Series] = None,
) -> PreparedDataset:
    """Execute chronological splitting, train-only scaling, and window generation."""
    n = len(df)
    L = int(config.observation_window)
    H = max(1, int(config.prediction_horizon))
    min_needed = L + H + 30
    if n < min_needed:
        raise ValueError(
            f"Dataset has {n} chronological rows, which is fewer than the minimum {min_needed} "
            f"required for observation_window={L} and prediction_horizon={H}."
        )

    total_ratio = config.train_ratio + config.val_ratio + config.test_ratio
    tr_r = config.train_ratio / total_ratio
    va_r = config.val_ratio / total_ratio

    train_end = int(n * tr_r)
    val_end = int(n * (tr_r + va_r))

    # Guarantee non-empty splits
    train_end = max(train_end, L + H + 5)
    val_end = max(val_end, train_end + 5)
    if val_end >= n - 4:
        raise ValueError(
            "Dataset too short to form non-empty train, validation, and test chronological splits."
        )

    feat_cols = [c for c in config.feature_columns if c in df.columns]
    for tc in config.target_columns:
        if tc not in feat_cols:
            feat_cols.insert(0, tc)
    config.feature_columns = feat_cols

    raw_features = df[feat_cols].to_numpy(dtype=np.float32)
    raw_targets = df[config.target_columns].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"].to_numpy() if "timestamp" in df.columns else np.arange(n)

    gt_arr = (
        df["ground_truth_anomaly"].to_numpy(dtype=np.int64)
        if "ground_truth_anomaly" in df.columns
        else None
    )
    atk_arr = attack_labels_series.to_numpy() if attack_labels_series is not None else None

    # Fit scalers EXCLUSIVELY on training rows [0 : train_end] to prevent data leakage
    feature_scaler = _make_scaler(config.scaler_type)
    target_scaler = _make_scaler(config.scaler_type)

    if feature_scaler is not None:
        feature_scaler.fit(raw_features[:train_end])
        scaled_features = feature_scaler.transform(raw_features).astype(np.float32)
    else:
        scaled_features = raw_features.copy()

    if target_scaler is not None:
        target_scaler.fit(raw_targets[:train_end])
        scaled_targets = target_scaler.transform(raw_targets).astype(np.float32)
    else:
        scaled_targets = raw_targets.copy()

    # Compute causal tabular rolling features (each row t uses only <= t)
    tab_all, tab_names = compute_causal_tabular_features(
        scaled_features, feat_cols, rolling_window=config.rolling_stat_window
    )
    tab_scaler = _make_scaler(config.scaler_type)
    if tab_scaler is not None:
        tab_scaler.fit(tab_all[:train_end])
        tab_all = tab_scaler.transform(tab_all).astype(np.float32)

    train_split = build_aligned_windows(
        scaled_features, tab_all, scaled_targets, raw_targets, timestamps,
        L, H, 0, train_end, gt_arr, atk_arr
    )
    val_split = build_aligned_windows(
        scaled_features, tab_all, scaled_targets, raw_targets, timestamps,
        L, H, train_end, val_end, gt_arr, atk_arr
    )
    test_split = build_aligned_windows(
        scaled_features, tab_all, scaled_targets, raw_targets, timestamps,
        L, H, val_end, n, gt_arr, atk_arr
    )

    return PreparedDataset(
        config=config,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        tab_scaler=tab_scaler,
        train=train_split,
        val=val_split,
        test=test_split,
        tabular_feature_names=tab_names,
        split_indices={"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)},
    )


def transform_for_inference(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    feature_scaler: Any,
    target_scaler: Any,
    tab_scaler: Any,
    attack_labels_series: Optional[pd.Series] = None,
) -> SplitData:
    """Apply previously fitted scalers and feature alignment to unseen data without refitting."""
    aligned = pd.DataFrame(index=df.index)
    missing_cols: List[str] = []

    for col in config.feature_columns:
        if col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce").ffill().bfill().fillna(0.0)
        else:
            # Pad missing auxiliary features with 0.0 (targets must exist, checked below)
            aligned[col] = 0.0
            missing_cols.append(col)

    for tc in config.target_columns:
        if tc not in df.columns:
            raise ValueError(f"Inference dataframe is missing required target column '{tc}'.")

    raw_features = aligned[config.feature_columns].to_numpy(dtype=np.float32)
    raw_targets = df[config.target_columns].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"].to_numpy() if "timestamp" in df.columns else np.arange(len(df))

    gt_arr = (
        df["ground_truth_anomaly"].to_numpy(dtype=np.int64)
        if "ground_truth_anomaly" in df.columns
        else None
    )
    atk_arr = attack_labels_series.to_numpy() if attack_labels_series is not None else None

    if feature_scaler is not None:
        scaled_features = feature_scaler.transform(raw_features).astype(np.float32)
    else:
        scaled_features = raw_features.copy()

    if target_scaler is not None:
        scaled_targets = target_scaler.transform(raw_targets).astype(np.float32)
    else:
        scaled_targets = raw_targets.copy()

    tab_all, _ = compute_causal_tabular_features(
        scaled_features, config.feature_columns, rolling_window=config.rolling_stat_window
    )
    if tab_scaler is not None:
        tab_all = tab_scaler.transform(tab_all).astype(np.float32)

    return build_aligned_windows(
        scaled_features,
        tab_all,
        scaled_targets,
        raw_targets,
        timestamps,
        config.observation_window,
        config.prediction_horizon,
        0,
        len(df),
        gt_arr,
        atk_arr,
    )


def inverse_transform_targets(y_scaled: np.ndarray, target_scaler: Any) -> np.ndarray:
    """Inverse-transform scaled predictions back to original ratio scale."""
    arr = np.asarray(y_scaled, dtype=np.float32)
    if target_scaler is None:
        return arr
    return target_scaler.inverse_transform(arr).astype(np.float32)


def save_preprocessing_artifacts(
    bundle_dir: Path,
    config: PreprocessingConfig,
    feature_scaler: Any,
    target_scaler: Any,
    tab_scaler: Any,
) -> Path:
    """Persist preprocessing config and fitted scalers for reproducible inference."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with open(bundle_dir / "preprocessing_config.json", "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2)
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "tab_scaler": tab_scaler,
        },
        bundle_dir / "scalers.joblib",
    )
    return bundle_dir


def load_preprocessing_artifacts(bundle_dir: Path) -> Tuple[PreprocessingConfig, Any, Any, Any]:
    """Load persisted preprocessing config and fitted scalers."""
    with open(bundle_dir / "preprocessing_config.json", "r", encoding="utf-8") as f:
        cfg = PreprocessingConfig.from_dict(json.load(f))
    scalers = joblib.load(bundle_dir / "scalers.joblib")
    return cfg, scalers["feature_scaler"], scalers["target_scaler"], scalers["tab_scaler"]
