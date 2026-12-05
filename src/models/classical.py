"""Baseline and classical multi-output forecasting models."""

from typing import List
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor


class PersistenceModel:
    """Naive last-observation persistence baseline."""

    def __init__(self, target_indices: List[int] = None):
        self.target_indices = target_indices if target_indices is not None else [0, 1]

    def fit(self, X_seq: np.ndarray, y: np.ndarray) -> "PersistenceModel":
        return self

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        return X_seq[:, -1, self.target_indices].astype(np.float32)


class RandomForestForecaster:
    """Multi-output Random Forest regressor on rolling statistical features."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 12,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X_tab: np.ndarray, y: np.ndarray) -> "RandomForestForecaster":
        self.model.fit(X_tab, y)
        return self

    def predict(self, X_tab: np.ndarray) -> np.ndarray:
        return self.model.predict(X_tab).astype(np.float32)


class GradientBoostingForecaster:
    """Multi-output Gradient Boosting regressor on rolling statistical features."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ):
        base = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
        )
        self.model = MultiOutputRegressor(base)

    def fit(self, X_tab: np.ndarray, y: np.ndarray) -> "GradientBoostingForecaster":
        self.model.fit(X_tab, y)
        return self

    def predict(self, X_tab: np.ndarray) -> np.ndarray:
        return self.model.predict(X_tab).astype(np.float32)
