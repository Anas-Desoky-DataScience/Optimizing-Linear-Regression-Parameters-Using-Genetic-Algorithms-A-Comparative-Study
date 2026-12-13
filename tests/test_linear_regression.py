import numpy as np

from src.linear_regression import LinearRegressorGD


def test_cost_and_gradients_match_hand_calculation():
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    w = np.array([1.0])
    b = 0.0
    alpha = 2.0

    cost = LinearRegressorGD.cost_function(w, b, X, y, alpha)
    grad_w, grad_b = LinearRegressorGD.gradients(w, b, X, y, alpha)

    assert np.isclose(cost, 1.75)
    assert np.allclose(grad_w, [-1.5])
    assert np.isclose(grad_b, -1.5)


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    w = rng.normal(size=3)
    b = 0.2
    alpha = 0.3
    eps = 1e-6

    grad_w, grad_b = LinearRegressorGD.gradients(w, b, X, y, alpha)
    numerical_w = np.empty_like(w)
    for j in range(w.size):
        step = np.zeros_like(w)
        step[j] = eps
        plus = LinearRegressorGD.cost_function(w + step, b, X, y, alpha)
        minus = LinearRegressorGD.cost_function(w - step, b, X, y, alpha)
        numerical_w[j] = (plus - minus) / (2 * eps)
    numerical_b = (
        LinearRegressorGD.cost_function(w, b + eps, X, y, alpha)
        - LinearRegressorGD.cost_function(w, b - eps, X, y, alpha)
    ) / (2 * eps)

    assert np.allclose(grad_w, numerical_w, atol=1e-6)
    assert np.isclose(grad_b, numerical_b, atol=1e-6)


def test_gradient_descent_learns_simple_linear_relation():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 2))
    y = 2.5 + X @ np.array([1.5, -2.0])
    model = LinearRegressorGD().fit(
        X, y, epochs=20_000, learning_rate=0.1, alpha=0.0,
        tolerance=1e-12, patience=200,
    )
    assert np.allclose(model.weights, [1.5, -2.0], atol=1e-5)
    assert np.isclose(model.bias, 2.5, atol=1e-5)


def test_target_column_vector_is_handled_safely():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0], [4.0], [6.0]])
    model = LinearRegressorGD().fit(X, y, epochs=5000, learning_rate=0.1, alpha=0.0)
    assert model.predict(X).shape == (3,)


def test_original_method_names_remain_compatible():
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    model = LinearRegressorGD()
    w = np.array([1.0])
    b = 0.0
    assert np.isclose(model.costfun(w, b, X, y, 2.0), 1.75)
    assert np.allclose(model.costfunderiv(w, b, y, X, 2.0), [-1.5])
    assert np.isclose(model.costfunderiv_w_bias(w, b, y, X), -1.5)
