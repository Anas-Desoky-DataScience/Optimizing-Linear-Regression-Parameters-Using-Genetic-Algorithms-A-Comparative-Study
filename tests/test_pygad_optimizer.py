import importlib.util
import numpy as np
import pytest

from src.genetic_algorithm import GAConfig
from src.pygad_optimizer import PyGADRegressorOptimizer


@pytest.mark.skipif(importlib.util.find_spec("pygad") is None, reason="PyGAD optional dependency is not installed")
def test_pygad_optimizer_runs_and_respects_bounds():
    objective = lambda x: float(np.sum((x - np.array([0.5, -1.0])) ** 2))
    config = GAConfig(population_size=30, generations=10, num_parents_mating=10)
    initial = np.random.default_rng(4).uniform(-2, 2, size=(30, 2))
    result = PyGADRegressorOptimizer(
        objective, 2, (-2, 2), config, random_state=5, initial_population=initial
    ).fit()
    assert result.best_solution.shape == (2,)
    assert np.all(result.best_solution >= -2)
    assert np.all(result.best_solution <= 2)
    assert np.isfinite(result.best_cost)
