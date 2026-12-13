"""Dataset loading and leakage-safe preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedDataset:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    feature_names: list[str]
    true_intercept: float | None = None
    true_coefficients: np.ndarray | None = None

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        return self.y_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).reshape(-1)

    def inverse_parameters(self, bias_scaled: float, weights_scaled: np.ndarray) -> tuple[float, np.ndarray]:
        weights_scaled = np.asarray(weights_scaled, dtype=float).reshape(-1)
        weights_original = self.y_scaler.scale_[0] * weights_scaled / self.x_scaler.scale_
        bias_original = (
            self.y_scaler.mean_[0]
            + self.y_scaler.scale_[0] * float(bias_scaled)
            - self.x_scaler.mean_ @ weights_original
        )
        return float(bias_original), weights_original


def _make_synthetic(random_state: int = 2026):
    rng = np.random.default_rng(random_state)
    n_samples = 1500
    n_features = 5
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    true_intercept = 5.0
    true_coefficients = np.array([3.0, -2.0, 4.0, 1.5, -3.5])
    noise = rng.normal(0.0, 1.0, size=n_samples)
    y = true_intercept + X @ true_coefficients + noise
    feature_names = [f"x{i + 1}" for i in range(n_features)]
    return X, y, feature_names, true_intercept, true_coefficients


def _load_raw_dataset(name: str):
    normalized = name.lower().replace("-", "_").replace(" ", "_")
    if normalized in {"synthetic", "synthetic_regression"}:
        return _make_synthetic()
    if normalized in {"diabetes", "sklearn_diabetes"}:
        dataset = load_diabetes()
        return (
            np.asarray(dataset.data, dtype=float),
            np.asarray(dataset.target, dtype=float),
            list(dataset.feature_names),
            None,
            None,
        )
    raise ValueError("Unknown dataset. Choose 'synthetic' or 'diabetes'.")


def prepare_dataset(name: str, split_seed: int = 42, test_size: float = 0.2) -> PreparedDataset:
    X, y, feature_names, true_intercept, true_coefficients = _load_raw_dataset(name)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=split_seed
    )

    # Fit scalers on training data only to prevent information leakage.
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).reshape(-1)
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).reshape(-1)

    return PreparedDataset(
        name=name,
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train_scaled,
        y_test=y_test_scaled,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        feature_names=feature_names,
        true_intercept=true_intercept,
        true_coefficients=true_coefficients,
    )
