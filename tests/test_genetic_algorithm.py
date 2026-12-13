import numpy as np

from src.genetic_algorithm import GAConfig, RealCodedGeneticAlgorithm


def test_ga_returns_valid_bounded_solution_and_improves_initial_population():
    target = np.array([1.2, -0.7, 2.0])
    objective = lambda x: float(np.sum((x - target) ** 2))
    config = GAConfig(
        population_size=60,
        generations=120,
        num_parents_mating=20,
        tournament_size=3,
        elitism=2,
        mutation_probability=0.15,
    )
    initial = np.random.default_rng(12).uniform(-3, 3, size=(60, 3))
    initial_best = min(objective(row) for row in initial)
    result = RealCodedGeneticAlgorithm(
        objective, 3, (-3, 3), config, random_state=9, initial_population=initial
    ).fit()

    assert result.best_solution.shape == (3,)
    assert np.all(result.best_solution >= -3)
    assert np.all(result.best_solution <= 3)
    assert result.best_cost <= initial_best
    assert len(result.history) == config.generations + 1
    assert result.n_evaluations > initial.shape[0]
    assert len(result.evaluation_history) == config.generations + 1
    assert result.evaluation_history[-1] == result.n_evaluations


def test_ga_is_reproducible_with_same_seed_and_initial_population():
    objective = lambda x: float(np.sum(x**2))
    config = GAConfig(population_size=30, generations=20, num_parents_mating=10)
    initial = np.random.default_rng(1).uniform(-2, 2, size=(30, 4))
    first = RealCodedGeneticAlgorithm(objective, 4, (-2, 2), config, 5, initial).fit()
    second = RealCodedGeneticAlgorithm(objective, 4, (-2, 2), config, 5, initial).fit()
    assert np.allclose(first.best_solution, second.best_solution)
    assert np.isclose(first.best_cost, second.best_cost)
