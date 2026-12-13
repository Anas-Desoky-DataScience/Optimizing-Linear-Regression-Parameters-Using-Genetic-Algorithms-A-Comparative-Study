"""PyGAD implementation using operators aligned with the from-scratch GA.

PyGAD is an optional dependency. Install it with `pip install pygad`.
"""
from __future__ import annotations

from typing import Callable
import numpy as np

from .genetic_algorithm import GAConfig, GAResult


class PyGADRegressorOptimizer:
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
        self.random_state = int(random_state)
        self.initial_population = None if initial_population is None else np.asarray(initial_population, dtype=float).copy()
        if self.initial_population is not None:
            expected = (self.config.population_size, self.n_genes)
            if self.initial_population.shape != expected:
                raise ValueError(f"initial_population must have shape {expected}.")

    def fit(self) -> GAResult:
        try:
            import pygad
        except ImportError as exc:
            raise ImportError(
                "PyGAD is not installed. Run `pip install -r requirements.txt` and try again."
            ) from exc

        evaluations = {"count": 0}
        history: list[float] = []
        evaluation_history: list[int] = []
        cfg = self.config
        lower, upper = self.lower, self.upper

        def fitness_func(ga_instance, solution, solution_idx):
            cost = float(self.objective(np.asarray(solution, dtype=float)))
            evaluations["count"] += 1
            if not np.isfinite(cost):
                return 0.0
            # PyGAD maximizes fitness; this monotonic transform minimizes cost.
            return 1.0 / (1.0 + max(0.0, cost))

        def crossover_func(parents, offspring_size, ga_instance):
            rng = ga_instance.numpy_random_generator
            offspring = np.empty(offspring_size, dtype=float)
            for i in range(offspring_size[0]):
                parent_1 = parents[i % parents.shape[0]]
                parent_2 = parents[(i + 1) % parents.shape[0]]
                if rng.random() < cfg.crossover_probability:
                    alpha = rng.uniform(-cfg.blend_alpha, 1.0 + cfg.blend_alpha, size=self.n_genes)
                    child = alpha * parent_1 + (1.0 - alpha) * parent_2
                else:
                    child = parent_1.copy()
                offspring[i] = np.clip(child, lower, upper)
            return offspring

        def mutation_func(offspring, ga_instance):
            rng = ga_instance.numpy_random_generator
            progress = ga_instance.generations_completed / max(1, cfg.generations)
            decay = max(0.10, 1.0 - 0.90 * progress)
            sigma = cfg.mutation_sigma_fraction * (upper - lower) * decay
            mask = rng.random(offspring.shape) < cfg.mutation_probability
            noise = rng.normal(0.0, sigma, size=offspring.shape)
            offspring[mask] += noise[mask]
            np.clip(offspring, lower, upper, out=offspring)
            return offspring

        def on_generation(ga_instance):
            _, best_fitness, _ = ga_instance.best_solution()
            history.append(float(1.0 / best_fitness - 1.0))
            evaluation_history.append(int(evaluations["count"]))

        if self.initial_population is None:
            initial_population = np.random.default_rng(self.random_state).uniform(
                lower, upper, size=(cfg.population_size, self.n_genes)
            )
        else:
            initial_population = self.initial_population.copy()

        initial_best_cost = min(float(self.objective(row)) for row in initial_population)
        history.append(initial_best_cost)
        evaluation_history.append(int(initial_population.shape[0]))

        ga_instance = pygad.GA(
            num_generations=cfg.generations,
            num_parents_mating=cfg.num_parents_mating,
            fitness_func=fitness_func,
            sol_per_pop=cfg.population_size,
            num_genes=self.n_genes,
            initial_population=initial_population,
            gene_space=[{"low": lower, "high": upper} for _ in range(self.n_genes)],
            gene_type=float,
            parent_selection_type="tournament",
            K_tournament=cfg.tournament_size,
            crossover_type=crossover_func,
            mutation_type=mutation_func,
            keep_elitism=cfg.elitism,
            random_seed=self.random_state,
            on_generation=on_generation,
            suppress_warnings=True,
        )
        ga_instance.run()
        best_solution, best_fitness, _ = ga_instance.best_solution()
        best_cost = float(self.objective(np.asarray(best_solution, dtype=float)))

        # Guard against tiny floating-point differences in the stored history.
        if history:
            history[-1] = min(history[-1], best_cost)
        return GAResult(
            best_solution=np.asarray(best_solution, dtype=float),
            best_cost=best_cost,
            history=history,
            evaluation_history=evaluation_history,
            n_evaluations=evaluations["count"],
            generations_completed=cfg.generations,
        )
