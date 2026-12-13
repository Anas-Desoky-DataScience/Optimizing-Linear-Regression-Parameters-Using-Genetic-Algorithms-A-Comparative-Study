"""Run the complete Genetic Algorithm vs Linear Regression comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments import run_experiments
from src.genetic_algorithm import GAConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Linear Regression optimizers.")
    parser.add_argument("--runs", type=int, default=5, help="Independent GA/GD runs per dataset.")
    parser.add_argument("--population", type=int, default=100, help="GA population size.")
    parser.add_argument("--generations", type=int, default=300, help="GA generations.")
    parser.add_argument("--output", type=str, default="results", help="Output directory.")
    parser.add_argument("--skip-pygad", action="store_true", help="Skip the ready-made PyGAD implementation.")
    args = parser.parse_args()

    config = GAConfig(
        population_size=args.population,
        generations=args.generations,
        num_parents_mating=max(2, args.population // 3),
        tournament_size=min(3, args.population),
        elitism=2,
        crossover_probability=0.9,
        blend_alpha=0.25,
        mutation_probability=0.10,
        mutation_sigma_fraction=0.05,
    )

    results, summary = run_experiments(
        output_dir=Path(args.output),
        runs=args.runs,
        ga_config=config,
        include_pygad=not args.skip_pygad,
    )
    print("\n=== Mean results across runs ===")
    print(summary.to_string(index=False))
    print(f"\nDetailed results saved in: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
