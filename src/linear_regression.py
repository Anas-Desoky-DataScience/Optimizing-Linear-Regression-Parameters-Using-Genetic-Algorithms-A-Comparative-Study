"""Batch Gradient Descent Linear Regression with L2 regularization.

The objective matches the one supplied by the student:

    J(w, b) = [sum((Xw + b - y)^2) + alpha * sum(w^2)] / (2m)

The intercept (bias) is not regularized.
"""
from __future__ import annotations

import numpy as np


class LinearRegressorGD:
    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.bias: float | None = None
        self.cost_history: list[float] = []
        self.n_iterations: int = 0
        self.converged: bool = False

    @staticmethod
    def _validate_data(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must contain at least one sample and one feature.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")
        return X, y

    @staticmethod
    def cost_function(
        weights: np.ndarray,
        bias: float,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = 0.0,
    ) -> float:
        X, y = LinearRegressorGD._validate_data(X, y)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.shape[0] != X.shape[1]:
            raise ValueError("The number of weights must equal the number of features.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        residuals = X @ weights + float(bias) - y
        m = X.shape[0]
        return float((residuals @ residuals + alpha * (weights @ weights)) / (2.0 * m))

    @staticmethod
    def gradients(
        weights: np.ndarray,
        bias: float,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        X, y = LinearRegressorGD._validate_data(X, y)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.shape[0] != X.shape[1]:
            raise ValueError("The number of weights must equal the number of features.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        m = X.shape[0]
        residuals = X @ weights + float(bias) - y
        grad_w = (X.T @ residuals + alpha * weights) / m
        grad_b = float(np.sum(residuals) / m)
        return grad_w, grad_b

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 20_000,
        learning_rate: float = 0.1,
        alpha: float = 0.1,
        tolerance: float = 1e-10,
        patience: int = 100,
        random_state: int = 42,
        initialization: str = "zeros",
    ) -> "LinearRegressorGD":
        X, y = self._validate_data(X, y)
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if patience <= 0:
            raise ValueError("patience must be positive.")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative.")

        rng = np.random.default_rng(random_state)
        if initialization == "zeros":
            self.weights = np.zeros(X.shape[1], dtype=float)
            self.bias = 0.0
        elif initialization == "random":
            self.weights = rng.uniform(-0.1, 0.1, size=X.shape[1])
            self.bias = float(rng.uniform(-0.1, 0.1))
        else:
            raise ValueError("initialization must be 'zeros' or 'random'.")

        self.cost_history = [self.cost_function(self.weights, self.bias, X, y, alpha)]
        self.n_iterations = 0
        self.converged = False
        no_improvement_count = 0

        for epoch in range(epochs):
            grad_w, grad_b = self.gradients(self.weights, self.bias, X, y, alpha)
            gradient_norm = float(np.sqrt(grad_w @ grad_w + grad_b**2))

            self.weights -= learning_rate * grad_w
            self.bias -= learning_rate * grad_b

            current_cost = self.cost_function(self.weights, self.bias, X, y, alpha)
            self.cost_history.append(current_cost)
            self.n_iterations = epoch + 1

            if gradient_norm <= tolerance:
                self.converged = True
                break

            previous_cost = self.cost_history[-2]
            relative_improvement = (previous_cost - current_cost) / max(1.0, abs(previous_cost))
            if relative_improvement >= 0 and relative_improvement <= tolerance:
                no_improvement_count += 1
            else:
                no_improvement_count = 0

            if no_improvement_count >= patience:
                self.converged = True
                break

        return self

    # Compatibility wrappers preserving the student's original method names.
    def costfun(self, weights, bias, input, ground_truth, _lambda):
        return self.cost_function(weights, bias, input, ground_truth, _lambda)

    def costfunderiv(self, weights, bias, ground_truth, input, _lambda):
        grad_w, _ = self.gradients(weights, bias, input, ground_truth, _lambda)
        return grad_w

    def costfunderiv_w_bias(self, weights, bias, ground_truth, input):
        _, grad_b = self.gradients(weights, bias, input, ground_truth, alpha=0.0)
        return grad_b

    # Compatibility with the student's original train() method signature.
    def train(
        self,
        input: np.ndarray,
        ground_truth: np.ndarray,
        epochs: int,
        learning_rate: float,
        _lambda: float,
        tolerance: float = 1e-10,
    ) -> tuple[np.ndarray, float]:
        self.fit(
            input,
            ground_truth,
            epochs=epochs,
            learning_rate=learning_rate,
            alpha=_lambda,
            tolerance=tolerance,
            initialization="random",
        )
        assert self.weights is not None and self.bias is not None
        return self.weights.copy(), float(self.bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or self.bias is None:
            raise RuntimeError("The model must be fitted before calling predict().")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.weights.shape[0]:
            raise ValueError("X must have shape (n_samples, n_features) matching the fitted model.")
        return X @ self.weights + self.bias

    @staticmethod
    def rmse(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
        prediction = np.asarray(prediction, dtype=float).reshape(-1)
        ground_truth = np.asarray(ground_truth, dtype=float).reshape(-1)
        if prediction.shape != ground_truth.shape:
            raise ValueError("prediction and ground_truth must have the same shape.")
        return float(np.sqrt(np.mean((prediction - ground_truth) ** 2)))
