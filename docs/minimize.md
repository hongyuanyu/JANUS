# Optimizing continuous parameters with JANUS

[README](../README.md) · [中文](minimize.zh-CN.md) · [Optuna integration](residuals.md)

Run `python -m pip install .` from the project root. For a local wheel, run `python -m pip install janus_optuna-0.4.0-py3-none-any.whl` from its directory. The distribution keeps the name `janus-optuna`. Direct optimization uses NumPy and cmaes without importing Optuna or creating a study.

## Start from a known point

Suppose two parameters should sum to 3 and differ by 1. Return the two signed errors so the model can distinguish predictions above and below each target.

```python
from janus_opt import minimize

def errors(x):
    return [x[0] + x[1] - 3, x[0] - x[1] - 1]

history = []
result = minimize(errors, bounds=[(-5, 5)] * 2, x0=[0, 0], max_evals=100,
                  target=1e-10, callback=history.append, seed=0)
print(result.x, result.fun, result.nfev, result.stop_reason)
```

The solution is near `[2, 1]`. Return a scalar to minimize it directly, including negative scores. A fixed-length vector means signed residuals. JANUS minimizes their sum of squares. If your model returns squared loss terms, take their square roots first to avoid squaring them again.

| Argument | Meaning |
| --- | --- |
| `bounds` | A finite lower and upper bound for each continuous parameter, in vector order |
| `max_evals` | Maximum number of evaluated points, including the start and any partial final population |
| `x0` | Optional initial center and first evaluated point. Otherwise sample around the midpoint |
| `target` | Stop at or below this loss. For vectors this means the sum of squares |
| `callback` | Receive the best result after each evaluation. Return `True` to stop, `False` or `None` to continue |
| `vectorized` | Evaluate a population at once and check the target and callback after each batch |
| `seed` | Fix the random stream for reproducibility |

The result contains the best evaluated parameters `x`, their loss `fun`, the number of evaluated points `nfev` and the `stop_reason`. When multiple conditions coincide, the priority is `target`, then `max_evals`, then `callback`. A progress snapshot may have no stop reason yet. Without an early stop, the run uses the entire budget.

## Batch evaluations

A simulator or GPU can often evaluate multiple candidates together. Set `vectorized=True` to receive an array of shape `(n, d)` with one candidate per row. Return `(n,)` for scalar losses or `(n, m)` for m signed errors per point. Keep the batch axis even if the final batch has only one row.

```python
import numpy as np
from janus_opt import minimize

def errors(points):
    a, b = points.T
    return np.column_stack([a + b - 3, a - b - 1])

result = minimize(errors, bounds=[(-5, 5)] * 2, x0=[0, 0], max_evals=100,
                  target=1e-10, vectorized=True, seed=0)
print(result.x, result.nfev, result.stop_reason)
```

Sequential search can use a new record to refine the next candidate within the same population. Batch mode proposes all points together. Even when the first row hits the target, the result includes every evaluated row and retains the best one. In our check the two examples evaluated 7 and 12 points respectively. The vectorized objective ran twice. Your function controls parallel execution.

The [color calibration example](../examples/batch_calibration.py) starts from an identity matrix and fits 72 channel errors across 24 synthetic RGB patches. Run `python examples/batch_calibration.py` from the project root.

## Upgrading from 0.3.7

The original `from janus_optuna import minimize` and `.[so]` installation commands still work. Existing Optuna sampler settings remain valid. To group advanced settings, use `JanusOptions`. Most studies need only a seed.

```python
from janus_optuna import JanusOptions, JanusSampler

sampler = JanusSampler(seed=0)
custom = JanusSampler(seed=0, options=JanusOptions(fuse_every=2))
```

`JanusSampler(x0=...)` takes a mapping of names to initial values for the population center. To set the first Optuna trial, use `study.enqueue_trial(...)`. For separate objectives, use the [multi-objective sampler](../examples/multi_objective.py).
