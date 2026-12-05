"""Core configuration, constants, and paths for NetTwin AI CLI replication pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DEMO_DATA_DIR = DATA_DIR / "demo"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    DEMO_DATA_DIR,
    MODELS_DIR,
    EXPERIMENTS_DIR,
    REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-8
TARGET_COLUMNS = ["tcp_udp_ratio_packets", "tcp_udp_ratio_bytes"]

DEFAULT_CONFIG = {
    "random_seed": 42,
    "observation_window": 24,
    "prediction_horizon": 1,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "scaler_type": "minmax",
    "aggregation_interval": "10min",
    "rolling_stat_window": 10,
    "epochs": 40,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "early_stopping_patience": 10,
    "hidden_size": 64,
    "dropout": 0.25,
    "n_estimators": 100,
    "max_depth": 12,
}

SUPPORTED_DATASETS = [
    "CESNET-TimeSeries24",
    "CIC-IDS2017",
    "UNSW-NB15",
    "IoT-23",
    "Custom CSV",
]

AVAILABLE_MODELS = [
    "Persistence",
    "Random Forest",
    "LSTM",
    "GRU",
    "CNN-LSTM",
    "AegisNet",
    "Gradient Boosting",
]
