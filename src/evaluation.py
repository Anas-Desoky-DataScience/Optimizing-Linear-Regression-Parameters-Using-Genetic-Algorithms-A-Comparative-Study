"""Shared objective and evaluation metrics for all optimizers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regularized_cost(chromosome: np.ndarray, X: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """Same objective as the student's implementation; chromosome = [bias, weights...]."""
    chromosome = np.asarray(chromosome, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if chromosome.size != X.shape[1] + 1:
        raise ValueError("Chromosome must contain one bias gene plus one gene per feature.")
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")
    bias = chromosome[0]
    weights = chromosome[1:]
    residuals = X @ weights + bias - y
    m = X.shape[0]
    return float((residuals @ residuals + alpha * (weights @ weights)) / (2.0 * m))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have identical shapes.")
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }
