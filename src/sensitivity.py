"""One-factor-at-a-time sensitivity analysis for the scratch GA."""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import prepare_dataset
from .evaluation import regularized_cost, regression_metrics
from .genetic_algorithm import GAConfig, RealCodedGeneticAlgorithm
from .experiments import DEFAULT_ALPHA, DEFAULT_BOUNDS


def run_sensitivity(
    output_dir: str | Path = "results/sensitivity",
    dataset_name: str = "synthetic",
    runs: int = 3,
    quick: bool = False,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_dataset(dataset_name)
    n_genes = data.X_train.shape[1] + 1
    alpha = DEFAULT_ALPHA
    objective = lambda chromosome: regularized_cost(chromosome, data.X_train, data.y_train, alpha)

    if quick:
        base_population = 40
        base_generations = 60
        levels = {
            "population_size": [20, 40, 60],
            "mutation_probability": [0.05, 0.10, 0.20],
            "crossover_probability": [0.60, 0.90, 1.00],
            "generations": [30, 60, 90],
        }
    else:
        base_population = 80
        base_generations = 150
        levels = {
            "population_size": [40, 80, 120],
            "mutation_probability": [0.05, 0.10, 0.20],
            "crossover_probability": [0.60, 0.90, 1.00],
            "generations": [75, 150, 225],
        }

    rows: list[dict] = []
    for factor, values in levels.items():
        for value in values:
            for run_idx in range(runs):
                seed = 200 + run_idx
                population_size = int(value) if factor == "population_size" else base_population
                generations = int(value) if factor == "generations" else base_generations
                mutation_probability = float(value) if factor == "mutation_probability" else 0.10
                crossover_probability = float(value) if factor == "crossover_probability" else 0.90
                config = GAConfig(
                    population_size=population_size,
                    generations=generations,
                    num_parents_mating=max(2, population_size // 3),
                    tournament_size=min(3, population_size),
                    elitism=2,
                    crossover_probability=crossover_probability,
                    blend_alpha=0.25,
                    mutation_probability=mutation_probability,
                    mutation_sigma_fraction=0.05,
                )
                initial_population = np.random.default_rng(seed + 10_000).uniform(
                    DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1], size=(population_size, n_genes)
                )
                optimizer = RealCodedGeneticAlgorithm(
                    objective=objective,
                    n_genes=n_genes,
                    bounds=DEFAULT_BOUNDS,
                    config=config,
                    random_state=seed,
                    initial_population=initial_population,
                )
                start = time.perf_counter()
                result = optimizer.fit()
                elapsed = time.perf_counter() - start
                prediction_scaled = data.X_test @ result.best_solution[1:] + result.best_solution[0]
                y_pred = data.inverse_target(prediction_scaled)
                y_true = data.inverse_target(data.y_test)
                metrics = regression_metrics(y_true, y_pred)
                rows.append({
                    "dataset": dataset_name,
                    "factor": factor,
                    "value": value,
                    "run_seed": seed,
                    "population_size": population_size,
                    "generations": generations,
                    "mutation_probability": mutation_probability,
                    "crossover_probability": crossover_probability,
                    "best_training_cost": result.best_cost,
                    "objective_evaluations": result.n_evaluations,
                    "execution_time_seconds": elapsed,
                    **{f"test_{key}": val for key, val in metrics.items()},
                })

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "sensitivity_runs.csv", index=False)
    summary = (
        results.groupby(["factor", "value"], as_index=False)
        .agg(
            best_training_cost_mean=("best_training_cost", "mean"),
            best_training_cost_std=("best_training_cost", "std"),
            test_MSE_mean=("test_MSE", "mean"),
            test_MSE_std=("test_MSE", "std"),
            test_R2_mean=("test_R2", "mean"),
            time_mean_seconds=("execution_time_seconds", "mean"),
            evaluations_mean=("objective_evaluations", "mean"),
        )
    )
    summary.to_csv(output_dir / "sensitivity_summary.csv", index=False)
    _plot_sensitivity(summary, output_dir, dataset_name)
    return summary


def _plot_sensitivity(summary: pd.DataFrame, output_dir: Path, dataset_name: str) -> None:
    for factor in summary["factor"].unique():
        subset = summary[summary["factor"] == factor].sort_values("value")
        fig, ax1 = plt.subplots(figsize=(8, 4.8))
        ax1.errorbar(
            subset["value"], subset["best_training_cost_mean"],
            yerr=subset["best_training_cost_std"].fillna(0),
            marker="o", capsize=4, label="Best training objective",
        )
        ax1.set_xlabel(factor.replace("_", " ").title())
        ax1.set_ylabel("Best training objective (lower is better)")
        ax1.set_title(f"GA sensitivity — {factor} — {dataset_name}")
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"sensitivity_{factor}.png", dpi=160)
        plt.close(fig)
