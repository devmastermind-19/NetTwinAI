"""Persist and compare experimental runs in JSON and CSV formats."""

from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import uuid

import pandas as pd

from src.config import EXPERIMENTS_DIR


REGISTRY_JSON = EXPERIMENTS_DIR / "registry.json"
REGISTRY_CSV = EXPERIMENTS_DIR / "experiments_log.csv"


@dataclass
class ExperimentRecord:
    """Structured metadata and results for one reproducible experiment run."""

    dataset_name: str
    dataset_source: str
    is_demonstration_data: bool
    target_mode: str
    is_exact_tcp_udp: bool
    selected_features: List[str]
    train_val_test_split: Dict[str, float]
    observation_window: int
    prediction_horizon: int
    model_architecture: str
    hyperparameters: Dict[str, Any]
    random_seed: int
    training_duration_sec: float
    forecasting_metrics: Dict[str, Any]
    anomaly_detection_metrics: Optional[Dict[str, Any]] = None
    experiment_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_experiments(registry_path: Path = REGISTRY_JSON) -> List[Dict[str, Any]]:
    """Load all saved experiment records."""
    if not registry_path.exists():
        return []
    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_experiment(
    record: ExperimentRecord,
    registry_path: Path = REGISTRY_JSON,
    csv_path: Path = REGISTRY_CSV,
) -> Path:
    """Append an experiment record to JSON registry and flat CSV log."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_experiments(registry_path)
    records.append(record.to_dict())
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, default=str)

    df = experiments_to_dataframe(records)
    df.to_csv(csv_path, index=False)
    return registry_path


def experiments_to_dataframe(records: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    """Flatten experiment records into a comparison DataFrame."""
    recs = records if records is not None else load_experiments()
    if not recs:
        return pd.DataFrame()

    rows = []
    for r in recs:
        fm = r.get("forecasting_metrics", {})
        pkt = fm.get("packets", {})
        byt = fm.get("bytes", {})
        am = r.get("anomaly_detection_metrics") or {}
        rows.append(
            {
                "Experiment ID": r.get("experiment_id"),
                "Timestamp": r.get("timestamp"),
                "Dataset": r.get("dataset_name"),
                "Source": r.get("dataset_source"),
                "Demo Data": r.get("is_demonstration_data"),
                "Target Mode": r.get("target_mode"),
                "Model": r.get("model_architecture"),
                "Window (L)": r.get("observation_window"),
                "Horizon (H)": r.get("prediction_horizon"),
                "Seed": r.get("random_seed"),
                "Train Sec": r.get("training_duration_sec"),
                "Packet MAE": pkt.get("mae"),
                "Packet RMSE": pkt.get("rmse"),
                "Packet R2": pkt.get("r2"),
                "Byte MAE": byt.get("mae"),
                "Byte RMSE": byt.get("rmse"),
                "Byte R2": byt.get("r2"),
                "Anomaly F1": am.get("f1_score"),
                "Anomaly Precision": am.get("precision"),
                "Anomaly Recall": am.get("recall"),
                "ROC-AUC": am.get("roc_auc"),
            }
        )
    return pd.DataFrame(rows)


def clear_experiments(
    registry_path: Path = REGISTRY_JSON,
    csv_path: Path = REGISTRY_CSV,
) -> None:
    """Clear saved experiment history."""
    if registry_path.exists():
        registry_path.unlink()
    if csv_path.exists():
        csv_path.unlink()
