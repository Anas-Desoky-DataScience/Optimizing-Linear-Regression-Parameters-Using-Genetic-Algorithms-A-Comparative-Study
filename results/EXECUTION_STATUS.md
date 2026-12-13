# Execution status of the included result files

## Main comparison

The main CSV files and convergence figures were generated in the available execution environment using:

- Datasets: Synthetic Regression and Scikit-learn Diabetes
- Runs: 5 independent seeds (100–104)
- GA population: 100
- GA generations: 300
- Elitism: 2
- Tournament size: 3
- Crossover probability: 0.9
- Mutation probability: 0.10
- L2 coefficient (`alpha`): 0.1

Executed methods:

- Batch Gradient Descent (own implementation): **Executed**
- GA from scratch: **Executed**
- Scikit-learn Ridge: **Executed**
- PyGAD: **Implemented, but not executed in this environment**

PyGAD was not installed, and package installation was unavailable because this environment could not resolve the package index. The PyGAD adapter and optional test are included. Install the requirements and rerun `python run_project.py` to obtain the complete four-method comparison. Do not treat the current main result files as the final four-method comparison.

## Sensitivity analysis

The one-factor-at-a-time GA sensitivity experiment was executed on the Synthetic dataset with two seeds. It varied population size, mutation probability, crossover probability, and generation count. Results are in `sensitivity/`. This is preliminary sensitivity evidence; increase the number of seeds if a more statistically stable analysis is required.
