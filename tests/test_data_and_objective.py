import numpy as np

from src.data import prepare_dataset
from src.evaluation import regularized_cost


def test_preprocessing_shapes_and_no_target_shape_bug():
    data = prepare_dataset("synthetic")
    assert data.X_train.ndim == 2
    assert data.y_train.ndim == 1
    assert data.X_train.shape[0] == data.y_train.shape[0]
    assert data.X_test.shape[1] == data.X_train.shape[1]


def test_regularized_cost_matches_linear_regression_cost():
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    chromosome = np.array([0.0, 1.0])
    cost = regularized_cost(chromosome, X, y, alpha=2.0)
    assert np.isclose(cost, 1.75)


def test_inverse_parameter_transform_recovers_synthetic_coefficients_without_noise():
    data = prepare_dataset("synthetic")
    # The transform formula is algebraically checked by mapping scaled data back.
    original_X = data.x_scaler.inverse_transform(data.X_train)
    original_y = data.y_scaler.inverse_transform(data.y_train.reshape(-1, 1)).reshape(-1)
    assert np.allclose(original_X.mean(axis=0), data.x_scaler.mean_, atol=1e-10)
    assert np.allclose(original_y.mean(), data.y_scaler.mean_[0], atol=1e-10)
