# Optimizing Linear Regression Parameters Using Genetic Algorithms
## A Comparative Study with Gradient-Based and Regularized Regression Methods

**Document status:** Methodology and preliminary results draft. The PyGAD experiment remains pending; therefore, this is not yet the final four-method report.

## Abstract
This project investigates the use of a real-coded Genetic Algorithm (GA) to optimize the parameters of a regularized Linear Regression model. The GA is compared with a Batch Gradient Descent implementation, a ready-made GA library (PyGAD), and Scikit-learn Ridge Regression. Experiments use a synthetic regression dataset with known generating coefficients and the built-in Diabetes dataset. All optimizers share the same regularized objective, and preprocessing statistics are learned from training data only. Performance is assessed using test-set regression metrics, training objective, convergence behavior, objective-evaluation count, and execution time.

## 1. Introduction
Linear Regression models the relationship between a set of input features and a continuous target. Estimating the model parameters can be formulated as an optimization problem. This project evaluates whether a population-based evolutionary method can approach the solution obtained by conventional gradient-based and regularized regression methods.

## 2. Problem Formulation
For `m` observations and `n` features:

\[
\hat y=Xw+b
\]

The shared objective is:

\[
J(w,b)=\frac{1}{2m}\left[\|Xw+b-y\|_2^2+\alpha\|w\|_2^2\right]
\]

The bias is not regularized. The same objective is used by the student's Gradient Descent and both GA implementations. Scikit-learn Ridge uses the same L2 penalty coefficient and has the same minimizer.

## 3. Methods

### 3.1 Batch Gradient Descent
The student's own Batch Gradient Descent implementation is retained. Input validation, safe target reshaping, reproducible initialization, cost-history recording, and convergence tracking are added.

### 3.2 Genetic Algorithm Encoding
Each real-valued chromosome represents a complete model:

`[bias, weight_1, weight_2, ..., weight_n]`

### 3.3 Genetic Operators
- Initialization: bounded random real-valued population.
- Selection: tournament selection.
- Crossover: BLX-alpha.
- Mutation: Gaussian mutation with a gradually decreasing standard deviation.
- Replacement: elitism.
- Termination: fixed number of generations.

### 3.4 PyGAD Implementation
The PyGAD implementation uses the same objective and initial population as the scratch implementation, together with tournament selection and custom BLX-alpha crossover and Gaussian mutation callbacks. PyGAD's fitness interface maximizes, so the minimized cost is transformed using `1/(1+J)`.

### 3.5 Conventional Baseline
Scikit-learn `Ridge(alpha=0.1, fit_intercept=True)` is used as the regularized regression baseline.

## 4. Datasets and Preprocessing

### 4.1 Synthetic Regression
The dataset is generated from:

\[
y=5+3x_1-2x_2+4x_3+1.5x_4-3.5x_5+\epsilon
\]

where features are sampled from a standard normal distribution and Gaussian noise is added. The known intercept and coefficients permit a parameter-recovery analysis.

### 4.2 Diabetes Dataset
The built-in Scikit-learn Diabetes regression dataset is used as a real-data benchmark.

### 4.3 Preprocessing
Both features and target are standardized. Scalers are fitted on the training split only. Predictions are inverse-transformed before calculating final test metrics in the original target units.

## 5. Experimental Protocol
The preliminary run used five independent seeds (100–104), a GA population of 100, 300 generations, two elite individuals, tournament size 3, crossover probability 0.9, mutation probability 0.10, and `alpha=0.1`.

The complete comparison should report:
- Test MSE, RMSE, MAE, and R-squared.
- Mean and standard deviation across repeated GA runs.
- Training regularized objective.
- Execution time and objective-evaluation count.
- Convergence against objective evaluations.
- Synthetic-data coefficient recovery.

## 6. Preliminary Results (PyGAD Pending)

The following results are actual outputs from the current five-run execution. They include only the methods that could be executed in the available environment. PyGAD is implemented but was not installed in that environment.

| Dataset | Method | Test MSE (mean) | Test RMSE (mean) | Test MAE (mean) | R² (mean) | Mean time (s) |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | Gradient Descent (own) | 0.983381 | 0.991655 | 0.793347 | 0.975410 | 0.0131 |
| Synthetic | GA (from scratch) | 0.983381 | 0.991656 | 0.793347 | 0.975410 | 1.4657 |
| Synthetic | Ridge (scikit-learn) | 0.983381 | 0.991655 | 0.793347 | 0.975410 | 0.0010 |
| Diabetes | Gradient Descent (own) | 2899.016161 | 53.842513 | 42.796335 | 0.452825 | 0.2993 |
| Diabetes | GA (from scratch) | 2901.442097 | 53.864951 | 42.866137 | 0.452367 | 1.2754 |
| Diabetes | Ridge (scikit-learn) | 2899.054556 | 53.842869 | 42.796235 | 0.452818 | 0.0008 |

### 6.1 Preliminary Interpretation

- On the synthetic dataset, the scratch GA reached test metrics very close to Gradient Descent and Ridge. The coefficient-recovery file also shows close estimates relative to the known generating coefficients.
- On the Diabetes dataset, the scratch GA achieved a slightly higher (worse) mean test MSE than Gradient Descent and Ridge. Its run-to-run standard deviation was non-zero, as expected for a stochastic optimizer.
- In this environment, the scratch GA required substantially more objective evaluations and wall-clock time than Gradient Descent and Ridge.
- These observations do not establish that GA is generally inferior or superior; they describe this problem, data split, parameter setting, and hardware environment.

For the synthetic dataset, the mean absolute intercept error was approximately 0.0017 and the coefficient RMSE was approximately 0.0190 for the three executed methods. The estimates are close to the known generating parameters.

### 6.2 Preliminary GA Sensitivity Analysis

A one-factor-at-a-time sensitivity analysis was run on the Synthetic dataset using two seeds. Across the tested settings, the best training objective remained close to 0.01130. Mean test MSE values were also close: 0.98374, 0.98332, and 0.98337 for population sizes 40, 80, and 120; 0.98356, 0.98332, and 0.98292 for mutation probabilities 0.05, 0.10, and 0.20; 0.98349, 0.98332, and 0.98339 for crossover probabilities 0.60, 0.90, and 1.00; and 0.98378, 0.98332, and 0.98339 for 75, 150, and 225 generations. These are preliminary two-run averages and should not be over-interpreted.

## 7. Discussion
Linear Regression with L2 regularization is a convex optimization problem. Conventional solvers exploit its mathematical structure and are expected to be more computationally efficient than a stochastic population-based search. The main value of the GA experiment is to evaluate how closely an evolutionary optimizer can approach the conventional solution and how its performance changes with population size, mutation, crossover, and generation count.

## 8. Limitations
- GA performance depends on chromosome bounds, population size, genetic operators, and random seed.
- The problem is convex and has efficient conventional solutions.
- Execution time is hardware- and software-dependent.
- The PyGAD experiment must be run before making the final four-method comparison.

## 9. Conclusion
To be completed after the PyGAD results and final parameter-sensitivity experiments are available.

## References
1. Scikit-learn, `Ridge` documentation: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
2. PyGAD, API documentation: https://pygad.readthedocs.io/en/latest/pygad.html
3. PyGAD, custom operators: https://pygad.readthedocs.io/en/latest/user_defined_operators.html
4. Course material: *AI Lab (Soft Computing), Genetic Algorithms* (provided course PDF).
