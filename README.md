## Module Structure

### Kernels

Kernels (covariance functions) define the similarity between data points and encode spatial smoothness assumptions about the mapped function.

| Kernel | Description | Parameters |
|:---|:---|:---|
| **RBFKernel** | Squared exponential matrix setup — infinitely smooth functions | `length_scale`, `variance` |
| **MaternKernel** | Generalizes RBF behavior with discrete smoothness control options | `length_scale`, `variance`, `nu` (0.5, 1.5, 2.5) |
| **LinearKernel** | Linear covariance mapping structures | `variance`, `bias` |
| **WhiteNoiseKernel** | Isolated target variance noise tracking parameters per point | `noise_level` |
| **CompositeKernel** | Summation interface uniting independent base elements | `kernels` (list) |

#### Selection Guide:
* **RBF** — Continuous trends, physical simulation dynamics.
* **Matérn $\nu=0.5$** — Rough paths lacking differentiability features (e.g., stock charts).
* **Matérn $\nu=1.5$** — Single-differentiable systems (excellent default for unknown spaces).
* **Matérn $\nu=2.5$** — Twice-differentiable trends scaling closely to RBF smoothness boundaries.
* **Linear** — Linear growth trends or raw baseline features inside a blended configuration.
* **White Noise** — Crucial baseline layer to account for observation measurement discrepancies.

### Linear Algebra Utilities

Core structural computation blocks leveraging Cholesky algorithms for mathematical runtime stability.

| Function | Description |
|:---|:---|
| `cholesky_solve(K, y, jitter)` | Solves $(K + \text{jitter} \cdot I)\alpha = y$ with systemic fallback parameters. |
| `multivariate_normal_log_pdf(x, mean, cov)` | Log probability calculation across multi-dimensional normal distributions. |
| `compute_marginal_likelihood(y, K, alpha, L)` | Core marginal tracking function mapping global likelihood values. |

### GP Models

| Class | Description | When to Use |
|:---|:---|:---|
| **GPBase** | Blueprint interface declaring layout criteria | Implementing customized alternative GP systems |
| **NoiselessGPRegression** | Exact sample tracking interpolation points | Deterministic environments or clean simulator traces |
| **NoisyGPRegression** | Regression assuming fixed data noise fields | Datasets with pre-calculated constant error bands |
| **GPRegression** | Comprehensive GP engine with hyperparameter learning | Standard usage requiring automated covariance learning |

### Bayesian Optimizer

Intelligently samples unknown function spaces to locate global optimization extremes with minimal objective executions.

#### Acquisition Routines:
* **Probability of Improvement (PI)** — Measures chance of exceeding current structural baseline thresholds.
* **Expected Improvement (EI)** — Measures magnitude bounds of upside potential (balances exploration and exploitation).

### Statistical Diagnostics

| Function | Description |
|:---|:---|
| `compute_r_squared(y_true, y_pred)` | Checks variance reduction levels across output predictions. |
| `compute_adjusted_r_squared(r_squared, n, p)` | Corrects raw metric values against high dimensionality expansion noise. |
| `compute_f_statistic(y_true, y_pred, n_params)` | Evaluates generalized model significance trends. |
| `compute_residual_standard_error(y_true, y_pred, n_params)` | Captures standard error bounds across lingering deviations. |
| `compute_aic_bic(n, rss, n_params, log_likelihood)` | Penalizes model configurations tracking overly complex paths. |
| `compute_comprehensive_statistics(...)` | High-level execution block executing complete diagnostics suite. |
| `effective_degrees_of_freedom(K, noise_variance)` | Tracks accurate parametric volume counts across non-parametric space. |
| `durbin_watson_test(residuals)` | Verifies presence of sequence residual serial autocorrelation pattern. |
| `breusch_pagan_test(residuals, X)` | Checks for changing variance trends across modeling spaces. |

#### Interpretation Reference:

| Statistic | Targets | Warnings |
|:---|:---|:---|
| **$R^2$** | $> 0.70$ | $< 0.50$ |
| **F-test p-value** | $< 0.05$ | $> 0.05$ |
| **Durbin-Watson** | $1.5 - 2.5$ | $< 1.5$ (Positive serial correlation) or $> 2.5$ (Negative serial correlation) |
| **Breusch-Pagan p-value** | $> 0.05$ | $< 0.05$ (Heteroscedasticity confirmed) |
| **$\Delta$ AIC/BIC** | $> 10$ | Minimal movement signifies redundant parameter expansions |

### Variable Selection

| Method | Class/Function | Best For |
|:---|:---|:---|
| **Mixed Stepwise** | `MixedSelection` | Standard bidirectional space searching loops ($p < 50$) |
| **Forward Selection** | `ForwardSelection` | Isolate rare active signals out of wide baseline data pools |
| **Backward Elimination** | `BackwardElimination` | Shrinking down heavily populated spaces ($p < 30$, $n > p$) |
| **Exhaustive Search** | `exhaustive_selection()` | Absolute certainty over highly restricted sub-spaces ($p \le 15$) |
| **ARD (Bayesian)** | `auto_relevance_determination()` | Smooth regularization path pruning through lengthscale optimizations |

### Visualization

| Function | Description |
|:---|:---|
| `plot_gp_regression(gp, X_train, y_train, X_test, ...)` | Displays mean paths bounded by multi-sigma uncertainty envelopes. |
| `plot_bayesian_optimization(optimizer, ...)` | Maps model approximations, acquisition curves, and utility convergence rates. |
| `plot_kernel_learning_comparison(...)` | Compares spatial tracking behaviors among various core configurations. |

## API Reference

### Base Kernel

```python
class Kernel:
    def __init__(self):
        self.params = {}  # Dictionary of kernel parameters

    def __call__(self, X1, X2=None) -> np.ndarray:
        """Compute covariance matrix between X1 and X2"""
        pass

    def gradient(self, X1, X2=None, param_name=None) -> np.ndarray:
        """Gradient of covariance w.r.t. parameter"""
        pass

    def set_params(self, **params):
        """Update kernel parameters by name"""
        self.params.update(params)
