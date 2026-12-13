"""Run reproducible comparisons across GD, scratch GA, PyGAD, and Ridge."""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .data import prepare_dataset
from .evaluation import regularized_cost, regression_metrics
from .genetic_algorithm import GAConfig, RealCodedGeneticAlgorithm
from .linear_regression import LinearRegressorGD
from .pygad_optimizer import PyGADRegressorOptimizer


DEFAULT_ALPHA = 0.1
DEFAULT_BOUNDS = (-3.0, 3.0)


def _evaluate_scaled_solution(solution, dataset, alpha):
    bias = float(solution[0])
    weights = np.asarray(solution[1:], dtype=float)
    model_prediction_scaled = dataset.X_test @ weights + bias
    y_pred = dataset.inverse_target(model_prediction_scaled)
    y_true = dataset.inverse_target(dataset.y_test)
    metrics = regression_metrics(y_true, y_pred)
    train_cost = regularized_cost(solution, dataset.X_train, dataset.y_train, alpha)
    return metrics, train_cost, y_true, y_pred


def _row(dataset_name, method, seed, metrics, train_cost, elapsed, evaluations):
    return {
        "dataset": dataset_name,
        "method": method,
        "seed": seed,
        **metrics,
        "train_regularized_cost": train_cost,
        "execution_time_seconds": elapsed,
        "objective_evaluations": evaluations,
    }


def run_experiments(
    output_dir: str | Path = "results",
    runs: int = 5,
    alpha: float = DEFAULT_ALPHA,
    ga_config: GAConfig | None = None,
    include_pygad: bool = True,
    datasets: tuple[str, ...] = ("synthetic", "diabetes"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = ga_config or GAConfig()
    all_rows: list[dict] = []
    histories: list[dict] = []
    recovery_rows: list[dict] = []
    pygad_available = True

    for dataset_name in datasets:
        dataset = prepare_dataset(dataset_name)
        n_genes = dataset.X_train.shape[1] + 1

        for run_idx in range(runs):
            seed = 100 + run_idx

            # 1) Student's Batch Gradient Descent implementation.
            gd = LinearRegressorGD()
            start = time.perf_counter()
            gd.fit(
                dataset.X_train,
                dataset.y_train,
                epochs=30_000,
                learning_rate=0.1,
                alpha=alpha,
                tolerance=1e-11,
                patience=200,
                random_state=seed,
                initialization="zeros",
            )
            elapsed = time.perf_counter() - start
            gd_solution = np.concatenate(([gd.bias], gd.weights))
            gd_metrics, gd_cost, _, _ = _evaluate_scaled_solution(gd_solution, dataset, alpha)
            all_rows.append(_row(dataset_name, "Gradient Descent (own)", seed, gd_metrics, gd_cost, elapsed, gd.n_iterations))
            histories.append({
                "dataset": dataset_name, "method": "Gradient Descent (own)", "seed": seed,
                "history": gd.cost_history, "evaluations": list(range(1, len(gd.cost_history) + 1)),
            })
            if dataset.true_coefficients is not None:
                est_bias, est_weights = dataset.inverse_parameters(gd.bias, gd.weights)
                recovery_rows.append(_recovery_row(dataset, "Gradient Descent (own)", seed, est_bias, est_weights))

            # Both GA implementations receive the same initial population per run.
            init_rng = np.random.default_rng(seed + 10_000)
            initial_population = init_rng.uniform(
                DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1], size=(config.population_size, n_genes)
            )
            objective = lambda chromosome: regularized_cost(
                chromosome, dataset.X_train, dataset.y_train, alpha
            )

            # 2) GA implemented from scratch.
            scratch_ga = RealCodedGeneticAlgorithm(
                objective=objective,
                n_genes=n_genes,
                bounds=DEFAULT_BOUNDS,
                config=config,
                random_state=seed,
                initial_population=initial_population,
            )
            start = time.perf_counter()
            scratch_result = scratch_ga.fit()
            elapsed = time.perf_counter() - start
            scratch_metrics, scratch_cost, _, _ = _evaluate_scaled_solution(scratch_result.best_solution, dataset, alpha)
            all_rows.append(_row(dataset_name, "GA (from scratch)", seed, scratch_metrics, scratch_cost, elapsed, scratch_result.n_evaluations))
            histories.append({
                "dataset": dataset_name, "method": "GA (from scratch)", "seed": seed,
                "history": scratch_result.history, "evaluations": scratch_result.evaluation_history,
            })
            if dataset.true_coefficients is not None:
                est_bias, est_weights = dataset.inverse_parameters(scratch_result.best_solution[0], scratch_result.best_solution[1:])
                recovery_rows.append(_recovery_row(dataset, "GA (from scratch)", seed, est_bias, est_weights))

            # 3) PyGAD with equivalent objective and custom BLX-alpha/Gaussian operators.
            if include_pygad and pygad_available:
                pygad_ga = PyGADRegressorOptimizer(
                    objective=objective,
                    n_genes=n_genes,
                    bounds=DEFAULT_BOUNDS,
                    config=config,
                    random_state=seed,
                    initial_population=initial_population,
                )
                try:
                    start = time.perf_counter()
                    pygad_result = pygad_ga.fit()
                    elapsed = time.perf_counter() - start
                    pygad_metrics, pygad_cost, _, _ = _evaluate_scaled_solution(pygad_result.best_solution, dataset, alpha)
                    all_rows.append(_row(dataset_name, "GA (PyGAD)", seed, pygad_metrics, pygad_cost, elapsed, pygad_result.n_evaluations))
                    histories.append({
                        "dataset": dataset_name, "method": "GA (PyGAD)", "seed": seed,
                        "history": pygad_result.history, "evaluations": pygad_result.evaluation_history,
                    })
                    if dataset.true_coefficients is not None:
                        est_bias, est_weights = dataset.inverse_parameters(pygad_result.best_solution[0], pygad_result.best_solution[1:])
                        recovery_rows.append(_recovery_row(dataset, "GA (PyGAD)", seed, est_bias, est_weights))
                except ImportError as exc:
                    print(f"[INFO] {exc} PyGAD experiments will be skipped.")
                    pygad_available = False

            # 4) Scikit-learn Ridge: alpha matches the student's L2 objective.
            ridge = Ridge(alpha=alpha, fit_intercept=True)
            start = time.perf_counter()
            ridge.fit(dataset.X_train, dataset.y_train)
            elapsed = time.perf_counter() - start
            ridge_solution = np.concatenate(([float(ridge.intercept_)], np.asarray(ridge.coef_, dtype=float)))
            ridge_metrics, ridge_cost, _, _ = _evaluate_scaled_solution(ridge_solution, dataset, alpha)
            all_rows.append(_row(dataset_name, "Ridge (scikit-learn)", seed, ridge_metrics, ridge_cost, elapsed, np.nan))
            histories.append({
                "dataset": dataset_name, "method": "Ridge (scikit-learn)", "seed": seed,
                "history": [ridge_cost], "evaluations": [1],
            })
            if dataset.true_coefficients is not None:
                est_bias, est_weights = dataset.inverse_parameters(ridge.intercept_, ridge.coef_)
                recovery_rows.append(_recovery_row(dataset, "Ridge (scikit-learn)", seed, est_bias, est_weights))

    results = pd.DataFrame(all_rows)
    summary = (
        results.groupby(["dataset", "method"], as_index=False)
        .agg(
            MSE_mean=("MSE", "mean"), MSE_std=("MSE", "std"),
            RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"), R2_mean=("R2", "mean"),
            train_cost_mean=("train_regularized_cost", "mean"),
            time_mean_seconds=("execution_time_seconds", "mean"),
            time_std_seconds=("execution_time_seconds", "std"),
            evaluations_mean=("objective_evaluations", "mean"),
        )
    )
    results.to_csv(output_dir / "run_results.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv", index=False)
    if recovery_rows:
        pd.DataFrame(recovery_rows).to_csv(output_dir / "synthetic_parameter_recovery.csv", index=False)
    _save_histories(histories, output_dir)
    return results, summary


def _recovery_row(dataset, method, seed, estimated_bias, estimated_weights):
    coefficient_errors = np.asarray(estimated_weights) - np.asarray(dataset.true_coefficients)
    return {
        "dataset": dataset.name,
        "method": method,
        "seed": seed,
        "true_intercept": dataset.true_intercept,
        "estimated_intercept": float(estimated_bias),
        "intercept_absolute_error": abs(float(estimated_bias) - float(dataset.true_intercept)),
        "coefficient_RMSE": float(np.sqrt(np.mean(coefficient_errors**2))),
        "coefficient_MAE": float(np.mean(np.abs(coefficient_errors))),
        **{f"true_{name}": float(value) for name, value in zip(dataset.feature_names, dataset.true_coefficients)},
        **{f"estimated_{name}": float(value) for name, value in zip(dataset.feature_names, estimated_weights)},
    }


def _save_histories(histories: list[dict], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for dataset_name in sorted({item["dataset"] for item in histories}):
        plt.figure(figsize=(9, 5))
        subset = [item for item in histories if item["dataset"] == dataset_name]
        methods = sorted({item["method"] for item in subset})
        all_eval_points = [int(value) for item in subset for value in item["evaluations"]]
        max_eval = max(all_eval_points)
        positive_points = [value for value in all_eval_points if value > 0]
        min_eval = min(positive_points) if positive_points else 1
        grid = np.unique(np.geomspace(min_eval, max_eval, 250).astype(int))

        for method in methods:
            method_items = [item for item in subset if item["method"] == method]
            if method == "Ridge (scikit-learn)":
                baseline = float(np.mean([item["history"][-1] for item in method_items]))
                plt.axhline(baseline, linestyle="--", label=f"{method} (constant solution)")
                continue

            curves = []
            for item in method_items:
                x = np.asarray(item["evaluations"], dtype=float)
                y = np.asarray(item["history"], dtype=float)
                # np.interp requires increasing x; evaluation counts are strictly increasing.
                curve = np.interp(grid, x, y, left=y[0], right=y[-1])
                curves.append(curve)
            mean_curve = np.mean(np.vstack(curves), axis=0)
            plt.plot(grid, mean_curve, label=method)

        plt.xscale("log")
        plt.xlabel("Objective evaluations (log scale)")
        plt.ylabel("Best training objective (lower is better)")
        plt.title(f"Convergence comparison — {dataset_name}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"convergence_{dataset_name}.png", dpi=160)
        plt.close()
