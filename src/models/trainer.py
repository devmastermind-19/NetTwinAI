"""Unified model training, early stopping, checkpointing, prediction, and bundle persistence."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import copy
import gc
import json
import random
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import MODELS_DIR
from src.data.preprocessing import (
    PreparedDataset,
    PreprocessingConfig,
    SplitData,
    inverse_transform_targets,
    load_preprocessing_artifacts,
    save_preprocessing_artifacts,
)
from src.models.classical import (
    GradientBoostingForecaster,
    PersistenceModel,
    RandomForestForecaster,
)
from src.models.neural import build_neural_model


NEURAL_MODEL_NAMES = {"lstm", "gru", "cnn-lstm", "aegisnet"}


@dataclass
class TrainingConfig:
    """Hyperparameters controlling training of a forecasting model."""

    model_name: str = "LSTM"
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 1e-3
    early_stopping_patience: int = 10
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.25
    n_estimators: int = 100
    max_depth: int = 12
    random_seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TrainedModelResult:
    """Container holding a trained model, training history, and test predictions."""

    model_name: str
    model_type: str  # 'neural', 'tabular', or 'baseline'
    model_obj: Any
    training_config: TrainingConfig
    history: Dict[str, List[float]] = field(default_factory=lambda: {"train_loss": [], "val_loss": []})
    best_epoch: int = 0
    best_val_loss: Optional[float] = None
    training_duration_sec: float = 0.0
    test_pred_raw: Optional[np.ndarray] = None
    val_pred_raw: Optional[np.ndarray] = None
    bundle_path: Optional[str] = None


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_neural(model: nn.Module, X_seq: np.ndarray, batch_size: int = 256) -> np.ndarray:
    if len(X_seq) == 0:
        return np.empty((0, 2), dtype=np.float32)
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            xb = torch.from_numpy(X_seq[start : start + batch_size]).float()
            out = model(xb).cpu().numpy()
            preds.append(out)
    return np.vstack(preds).astype(np.float32)


def predict_with_model(
    model_obj: Any,
    model_type: str,
    split: SplitData,
    target_scaler: Any,
    clip_ratios: bool = True,
) -> np.ndarray:
    """Generate unscaled dual-target predictions on a SplitData instance."""
    if model_type == "neural":
        y_pred_scaled = _predict_neural(model_obj, split.X_seq)
    elif model_type == "tabular":
        y_pred_scaled = model_obj.predict(split.X_tab)
    elif model_type == "baseline":
        y_pred_scaled = model_obj.predict(split.X_seq)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    y_pred_raw = inverse_transform_targets(y_pred_scaled, target_scaler)
    if clip_ratios:
        y_pred_raw = np.clip(y_pred_raw, 0.0, 1.0)
    return y_pred_raw


def train_model(
    prepared: PreparedDataset,
    t_cfg: TrainingConfig,
    on_epoch_end: Optional[Callable[[int, int, float, float], None]] = None,
) -> TrainedModelResult:
    """Train the requested model on prepared splits and evaluate on val/test."""
    set_global_seed(t_cfg.random_seed)
    start_time = time.perf_counter()
    key = t_cfg.model_name.strip().lower()

    if key == "persistence":
        target_indices = [
            prepared.config.feature_columns.index(tc)
            for tc in prepared.config.target_columns
        ]
        model_obj = PersistenceModel(target_indices=target_indices).fit(
            prepared.train.X_seq, prepared.train.y_scaled
        )
        duration = time.perf_counter() - start_time
        val_pred = predict_with_model(model_obj, "baseline", prepared.val, prepared.target_scaler)
        test_pred = predict_with_model(model_obj, "baseline", prepared.test, prepared.target_scaler)
        return TrainedModelResult(
            model_name="Persistence",
            model_type="baseline",
            model_obj=model_obj,
            training_config=t_cfg,
            training_duration_sec=round(duration, 4),
            val_pred_raw=val_pred,
            test_pred_raw=test_pred,
        )

    if key in {"random forest", "random_forest", "randomforest"}:
        model_obj = RandomForestForecaster(
            n_estimators=t_cfg.n_estimators,
            max_depth=t_cfg.max_depth,
            random_state=t_cfg.random_seed,
            n_jobs=2,  # gentle on 8GB RAM laptops
        ).fit(prepared.train.X_tab, prepared.train.y_scaled)
        duration = time.perf_counter() - start_time
        val_pred = predict_with_model(model_obj, "tabular", prepared.val, prepared.target_scaler)
        test_pred = predict_with_model(model_obj, "tabular", prepared.test, prepared.target_scaler)
        return TrainedModelResult(
            model_name="Random Forest",
            model_type="tabular",
            model_obj=model_obj,
            training_config=t_cfg,
            training_duration_sec=round(duration, 4),
            val_pred_raw=val_pred,
            test_pred_raw=test_pred,
        )

    if key in {"gradient boosting", "gradient_boosting", "gradientboosting"}:
        model_obj = GradientBoostingForecaster(
            n_estimators=t_cfg.n_estimators,
            max_depth=min(6, max(2, t_cfg.max_depth // 2)),
            learning_rate=min(0.2, max(0.01, t_cfg.learning_rate * 50)),
            random_state=t_cfg.random_seed,
        ).fit(prepared.train.X_tab, prepared.train.y_scaled)
        duration = time.perf_counter() - start_time
        val_pred = predict_with_model(model_obj, "tabular", prepared.val, prepared.target_scaler)
        test_pred = predict_with_model(model_obj, "tabular", prepared.test, prepared.target_scaler)
        return TrainedModelResult(
            model_name="Gradient Boosting",
            model_type="tabular",
            model_obj=model_obj,
            training_config=t_cfg,
            training_duration_sec=round(duration, 4),
            val_pred_raw=val_pred,
            test_pred_raw=test_pred,
        )

    if key in NEURAL_MODEL_NAMES:
        input_dim = prepared.train.X_seq.shape[2]
        model_obj = build_neural_model(
            model_name=t_cfg.model_name,
            input_dim=input_dim,
            hidden_size=t_cfg.hidden_size,
            num_layers=t_cfg.num_layers,
            dropout=t_cfg.dropout,
            output_dim=2,
        )
        optimizer = torch.optim.Adam(model_obj.parameters(), lr=t_cfg.learning_rate)
        criterion = nn.MSELoss()

        train_ds = TensorDataset(
            torch.from_numpy(prepared.train.X_seq).float(),
            torch.from_numpy(prepared.train.y_scaled).float(),
        )
        train_loader = DataLoader(train_ds, batch_size=t_cfg.batch_size, shuffle=False)

        X_val_t = torch.from_numpy(prepared.val.X_seq).float()
        y_val_t = torch.from_numpy(prepared.val.y_scaled).float()

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model_obj.state_dict())
        best_epoch = 1
        patience_counter = 0

        for epoch in range(1, t_cfg.epochs + 1):
            model_obj.train()
            running_loss = 0.0
            n_items = 0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                pred = model_obj(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_obj.parameters(), max_norm=2.0)
                optimizer.step()
                running_loss += float(loss.item()) * len(xb)
                n_items += len(xb)

            train_loss = running_loss / max(1, n_items)

            model_obj.eval()
            with torch.no_grad():
                val_out = model_obj(X_val_t)
                val_loss = float(criterion(val_out, y_val_t).item())

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if on_epoch_end is not None:
                on_epoch_end(epoch, t_cfg.epochs, train_loss, val_loss)

            if val_loss < best_val_loss - 1e-7:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model_obj.state_dict())
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= t_cfg.early_stopping_patience:
                    break

        model_obj.load_state_dict(best_state)
        duration = time.perf_counter() - start_time
        val_pred = predict_with_model(model_obj, "neural", prepared.val, prepared.target_scaler)
        test_pred = predict_with_model(model_obj, "neural", prepared.test, prepared.target_scaler)
        gc.collect()

        return TrainedModelResult(
            model_name=t_cfg.model_name,
            model_type="neural",
            model_obj=model_obj,
            training_config=t_cfg,
            history=history,
            best_epoch=best_epoch,
            best_val_loss=round(best_val_loss, 6),
            training_duration_sec=round(duration, 4),
            val_pred_raw=val_pred,
            test_pred_raw=test_pred,
        )

    raise ValueError(f"Unknown model_name '{t_cfg.model_name}'")


def save_trained_bundle(
    result: TrainedModelResult,
    prepared: PreparedDataset,
    bundle_name: str,
) -> Path:
    """Persist trained model weights, config, and preprocessing scalers to disk."""
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in bundle_name)
    bundle_dir = MODELS_DIR / safe_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    save_preprocessing_artifacts(
        bundle_dir,
        prepared.config,
        prepared.feature_scaler,
        prepared.target_scaler,
        prepared.tab_scaler,
    )

    meta = {
        "model_name": result.model_name,
        "model_type": result.model_type,
        "training_config": result.training_config.to_dict(),
        "input_dim": int(prepared.train.X_seq.shape[2]),
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "training_duration_sec": result.training_duration_sec,
        "history": result.history,
    }
    with open(bundle_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if result.model_type == "neural":
        torch.save(result.model_obj.state_dict(), bundle_dir / "model_weights.pt")
    else:
        joblib.dump(result.model_obj, bundle_dir / "model_obj.joblib")

    result.bundle_path = str(bundle_dir)
    return bundle_dir


def load_trained_bundle(
    bundle_dir: Path,
) -> Tuple[Any, str, str, PreprocessingConfig, Any, Any, Any, Dict[str, Any]]:
    """Load saved model and matching preprocessing artifacts for unseen-data inference."""
    bundle_dir = Path(bundle_dir)
    prep_cfg, feat_scaler, tgt_scaler, tab_scaler = load_preprocessing_artifacts(bundle_dir)
    with open(bundle_dir / "model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta["model_name"]
    model_type = meta["model_type"]
    t_cfg = TrainingConfig.from_dict(meta["training_config"])

    if model_type == "neural":
        model_obj = build_neural_model(
            model_name=model_name,
            input_dim=int(meta["input_dim"]),
            hidden_size=t_cfg.hidden_size,
            num_layers=t_cfg.num_layers,
            dropout=t_cfg.dropout,
            output_dim=2,
        )
        state = torch.load(bundle_dir / "model_weights.pt", map_location="cpu", weights_only=True)
        model_obj.load_state_dict(state)
        model_obj.eval()
    else:
        model_obj = joblib.load(bundle_dir / "model_obj.joblib")

    return model_obj, model_name, model_type, prep_cfg, feat_scaler, tgt_scaler, tab_scaler, meta


def list_saved_bundles() -> List[Dict[str, Any]]:
    """Return metadata summaries of all saved model bundles in models/."""
    bundles: List[Dict[str, Any]] = []
    if not MODELS_DIR.exists():
        return bundles
    for sub in sorted(MODELS_DIR.iterdir()):
        meta_path = sub / "model_meta.json"
        prep_path = sub / "preprocessing_config.json"
        if sub.is_dir() and meta_path.exists() and prep_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                with open(prep_path, "r", encoding="utf-8") as f:
                    prep = json.load(f)
                bundles.append(
                    {
                        "bundle_id": sub.name,
                        "path": str(sub),
                        "model_name": meta.get("model_name"),
                        "model_type": meta.get("model_type"),
                        "dataset_name": prep.get("dataset_name", ""),
                        "observation_window": prep.get("observation_window"),
                        "prediction_horizon": prep.get("prediction_horizon"),
                        "feature_columns": prep.get("feature_columns", []),
                        "training_duration_sec": meta.get("training_duration_sec"),
                    }
                )
            except Exception:
                continue
    return bundles
