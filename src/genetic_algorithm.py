"""A real-coded Genetic Algorithm implemented from scratch using NumPy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 100
    generations: int = 300
    num_parents_mating: int = 30
    tournament_size: int = 3
    elitism: int = 2
    crossover_probability: float = 0.9
    blend_alpha: float = 0.25
    mutation_probability: float = 0.10
    mutation_sigma_fraction: float = 0.05

    def validate(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4.")
        if self.generations < 1:
            raise ValueError("generations must be positive.")
        if not 1 <= self.num_parents_mating <= self.population_size:
            raise ValueError("num_parents_mating must be between 1 and population_size.")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be between 2 and population_size.")
        if not 0 <= self.elitism < self.population_size:
            raise ValueError("elitism must be in [0, population_size).")
        for name, value in (
            ("crossover_probability", self.crossover_probability),
            ("mutation_probability", self.mutation_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.blend_alpha < 0 or self.mutation_sigma_fraction < 0:
            raise ValueError("blend_alpha and mutation_sigma_fraction must be non-negative.")


@dataclass
class GAResult:
    best_solution: np.ndarray
    best_cost: float
    history: list[float]
    evaluation_history: list[int]
    n_evaluations: int
    generations_completed: int


class RealCodedGeneticAlgorithm:
    """Minimize a scalar objective over a bounded real-valued chromosome.

    Operators:
      * Tournament selection (minimization-aware)
      * BLX-alpha crossover
      * Gaussian mutation with a linearly decreasing standard deviation
      * Elitist replacement
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        n_genes: int,
        bounds: tuple[float, float] = (-5.0, 5.0),
        config: GAConfig | None = None,
        random_state: int = 42,
        initial_population: np.ndarray | None = None,
    ) -> None:
        self.objective = objective
        self.n_genes = int(n_genes)
        self.lower, self.upper = map(float, bounds)
        self.config = config or GAConfig()
        self.config.validate()
        if self.n_genes < 1:
            raise ValueError("n_genes must be positive.")
        if not self.lower < self.upper:
            raise ValueError("bounds must satisfy lower < upper.")
        self.rng = np.random.default_rng(random_state)
        self.initial_population = None if initial_population is None else np.asarray(initial_population, dtype=float).copy()
        if self.initial_population is not None:
            expected = (self.config.population_size, self.n_genes)
            if self.initial_population.shape != expected:
                raise ValueError(f"initial_population must have shape {expected}.")
            if np.any(self.initial_population < self.lower) or np.any(self.initial_population > self.upper):
                raise ValueError("initial_population contains values outside the configured bounds.")

    def _evaluate_population(self, population: np.ndarray) -> np.ndarray:
        costs = np.empty(population.shape[0], dtype=float)
        for i, chromosome in enumerate(population):
            costs[i] = float(self.objective(chromosome.copy()))
        if not np.isfinite(costs).all():
            raise FloatingPointError("The objective returned a non-finite cost.")
        return costs

    def _tournament_select(self, population: np.ndarray, costs: np.ndarray) -> np.ndarray:
        contestants = self.rng.choice(
            population.shape[0], size=self.config.tournament_size, replace=False
        )
        winner = contestants[np.argmin(costs[contestants])]
        return population[winner].copy()

    def _crossover(self, parent_1: np.ndarray, parent_2: np.ndarray) -> np.ndarray:
        if self.rng.random() >= self.config.crossover_probability:
            return parent_1.copy()
        alpha = self.rng.uniform(-self.config.blend_alpha, 1.0 + self.config.blend_alpha, size=self.n_genes)
        child = alpha * parent_1 + (1.0 - alpha) * parent_2
        return np.clip(child, self.lower, self.upper)

    def _mutate(self, chromosome: np.ndarray, generation: int) -> np.ndarray:
        # Reduce mutation magnitude gradually: exploration early, finer search later.
        progress = generation / max(1, self.config.generations)
        decay = max(0.10, 1.0 - 0.90 * progress)
        sigma = self.config.mutation_sigma_fraction * (self.upper - self.lower) * decay
        mask = self.rng.random(self.n_genes) < self.config.mutation_probability
        if np.any(mask):
            chromosome[mask] += self.rng.normal(0.0, sigma, size=int(mask.sum()))
        return np.clip(chromosome, self.lower, self.upper)

    def fit(self) -> GAResult:
        if self.initial_population is None:
            population = self.rng.uniform(
                self.lower,
                self.upper,
                size=(self.config.population_size, self.n_genes),
            )
        else:
            population = self.initial_population.copy()

        costs = self._evaluate_population(population)
        n_evaluations = population.shape[0]
        best_idx = int(np.argmin(costs))
        best_solution = population[best_idx].copy()
        best_cost = float(costs[best_idx])
        history = [best_cost]

        n_offspring = self.config.population_size - self.config.elitism
        evaluation_history = [n_evaluations]
        for generation in range(1, self.config.generations + 1):
            elite_indices = np.argsort(costs)[: self.config.elitism]
            elite_population = population[elite_indices].copy()
            elite_costs = costs[elite_indices].copy()
            offspring = []

            mating_pool = np.vstack(
                [self._tournament_select(population, costs) for _ in range(self.config.num_parents_mating)]
            )

            while len(offspring) < n_offspring:
                p1_idx, p2_idx = self.rng.integers(0, mating_pool.shape[0], size=2)
                child = self._crossover(mating_pool[p1_idx], mating_pool[p2_idx])
                child = self._mutate(child, generation)
                offspring.append(child)

            offspring_population = np.asarray(offspring, dtype=float)
            offspring_costs = self._evaluate_population(offspring_population)
            population = np.vstack((elite_population, offspring_population))
            costs = np.concatenate((elite_costs, offspring_costs))
            n_evaluations += offspring_population.shape[0]
            evaluation_history.append(n_evaluations)

            generation_best_idx = int(np.argmin(costs))
            generation_best_cost = float(costs[generation_best_idx])
            if generation_best_cost < best_cost:
                best_cost = generation_best_cost
                best_solution = population[generation_best_idx].copy()
            history.append(best_cost)

        return GAResult(
            best_solution=best_solution,
            best_cost=best_cost,
            history=history,
            evaluation_history=evaluation_history,
            n_evaluations=n_evaluations,
            generations_completed=self.config.generations,
        )
