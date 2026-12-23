# Using signed residuals with JANUS

[中文](residuals.zh-CN.md) · [README](../README.md)

A red channel target of 100 gives predictions of 98 and 102 the same squared error of 4. The residuals are −2 and +2. Preserving their signs lets JANUS estimate how each parameter moves each error. It fits this Jacobian from past evaluations without calling the simulator again.

## Automatic settings

Use `from janus_optuna import minimize` for bounded continuous parameters. The objective receives a 1-D NumPy array. A scalar is minimized directly. A fixed-length 1-D vector is minimized as a sum of squares. The result contains the best evaluated point `x`, its score `fun` and the number of calls `nfev`. A partial final population counts toward the exact evaluation budget.

- **Signed residuals.** The default continuous single-objective sampler solves one least-squares problem per generation in the span of observed parameter changes, starting after the first complete population. No rank setting is needed. In sequential search each record improvement earns another correction, up to half a population including the initial proposal. A full-rank fit centers guided exploration at the bounded first proposal by default. Set `cmix_candidate_center="mean"` to keep the distribution mean as the center. Setting an explicit candidate fraction disables sequential corrections. [Derivation](projected-model.md) · [Results](../benchmarks/feedback.md)
- **Components and overrides.** Nonnegative component losses are square-rooted before fitting a local Jacobian. A numeric `gn_lambda` or a nondefault `gn_ridge` selects the conventional damped Gauss–Newton fit. Automatic exploration damping reflects mean curvature and unexplained variation.
- **Refitting.** After warm-up, other models refit every generation with more than D complete component observations or at least D + 2 continuous scalar observations. D is the parameter count. Otherwise they attempt a fit every four generations.
- **Scalar scores.** The default continuous model uses a regularized local quadratic and follows positive curvature. Discrete parameters and insufficient observations use a linear fallback. Degenerate fits can leave the slots to the host.
- **Population allocation.** With `cmix_candidate_frac="auto"`, a scalar fit contributes at most one local candidate. A fit with an available parameter-space metric also guides roughly 40% of the population. A numeric fraction in [0, 1] overrides the automatic allocation. Set `cmix_candidate_frac=0.4` and `fuse_every=4` for the 0.3.0 scalar policy.
- **Stagnation and restarts.** If both the best and middle-ranked scores stop improving, the default continuous scalar search tries changing one parameter at a time. If none of these trials improved the incumbent, the last quarter of full probe batches jointly sample all variables with a randomized Latin hypercube. An improvement triggers local refinement. Otherwise the best finite joint sample seeds the next run when available. All evaluations count against the budget. Residuals, components, discrete variables and sampler `n_jobs>1` keep the previous policy. Set `cmix_candidate_frac=0` to retain the 0.3.1 scalar allocation and single run. [Comparison](../benchmarks/joint-search.md)
- **Overrides.** In `JanusSampler`, supply numeric `gn_lambda`, `cmix_lambda`, `gn_window` or `fuse_every` to override the defaults. Use `pseudo_mode="linear"` to request a linear scalar model. Use a fresh study when comparing versions as seeded paths can change.

## Optuna

From this checkout, use `python -m pip install ".[so]"` for single-objective studies. The NumPy-based `cmaes` package supplies the population update. Multi-objective studies need only `python -m pip install .`. Both samplers can use the signed errors below.

```python
r = (prediction - reference).ravel()
trial.set_user_attr("signed_residuals", r.tolist())
return float((r**2).mean())
```

Use a finite vector with fixed units, order and length. For color patches, order by patch index and then by RGB channel. Both samplers in this checkout accept `signed_residuals`. If you only have nonnegative losses, use `component_losses`. The multi-objective sampler prefers a consistent window of signed errors, then a full window of component losses, then a scalar fit by default. The objectives still determine Pareto survival.

## Ray Tune

This checkout needs neither PyTorch nor EvoTorch. The change of CMA-ES backend changes seeded trajectories. Start a new study if you have a checkpoint from the previous backend. The earlier homepage replays use the [previous implementation](https://github.com/hongyuanyu/JANUS/tree/1bd04f8c233b4291ab9a955abcdda2d1552b54e2).

```bash
python -m pip install ".[ray]"
python -m examples.ray_tune_residuals --compare --runs 10 --trials 160 --csv ray-results.csv
python -m examples.ray_tune_residuals --trials 160
```

The second command exercises the searchers sequentially. The third launches Tune. The [example](../examples/ray_tune_residuals.py) fits a 3×3 color correction matrix to 24 synthetic patches. Send the scalar and all 72 signed channel errors in the same final report.

```python
from ray import tune
from janus_optuna.ray_tune import JanusSearch

search = JanusSearch(metric="loss", mode="min", seed=0)
# Inside the trainable
r = (prediction - reference).ravel()
tune.report({"loss": float(r @ r), "signed_residuals": r.tolist()})
```

Use `search` as the `search_alg` in `tune.TuneConfig`. The example uses `ConcurrencyLimiter` to batch one population at a time. The adapter matches trial IDs and saves the vector before Optuna closes each trial. A scored report with a missing, nonfinite or incorrectly sized vector produces a warning and a failed Optuna trial. The Ray result grid can still contain that trial. Use `points_to_evaluate` to score initial points. For scalar-only trials use Ray's regular `OptunaSearch`.

**Paired comparison.** Both searchers used the same `JanusSampler` with cmaes 0.13.1, initial points and 160 evaluations per seed. Across seeds 0–9, median best sum of squares was 0.009501 with scalar feedback and 1.29 × 10⁻³¹ with signed residuals. This noiseless linear fit reaches floating-point precision. Signed feedback had lower loss in 10 of 10 pairs. [All runs](../assets/ray-signed-vs-scalar.csv)

Separately, a two-CPU local Ray 2.61.0 run verified the parameters, score and 72 residuals for each of 50 trials. The adapter uses Ray's internal trial mapping. Run `tests/test_ray_tune.py` when upgrading Ray. Residuals enter the logs and checkpoints, so report only the errors needed for calibration.

## pymoo

```bash
python -m pip install ".[pymoo]"
python -m examples.pymoo_residuals --start-seed 10 --runs 20
python -m examples.pymoo_residuals --runs 30 --csv results.csv
```

The [ask/tell example](../examples/pymoo_residuals.py) fits shared RGB gains and a black level under two illuminants. Each evaluation returns two mean squared errors in `F` and 144 signed errors in `signed_residuals`. SMS-EMOA uses the two objectives for survival. After three generations, JANUS replaces at most one offspring per generation. Every run uses 12 generations of 24 evaluations.

The first run command reproduces the 20 pairs below. The second also includes the 10 exploratory pairs and writes all 30 to CSV. In the directional variant, the weight on one illuminant goes from 0 to 1 in nine equally spaced steps. The other receives the remaining weight. Each residual group is scaled by the square root of its weight before the fit.

![Paired hypervolume changes for seeds 10–29. Weighted steps improved hypervolume in all 20 runs.](../assets/pymoo-residuals.png)

| Strategy | What determines the proposal | Hypervolume wins over baseline | Median paired change in hypervolume |
| --- | --- | ---: | ---: |
| `baseline` | SMS-EMOA | — | — |
| `metric` | Sampling covariance from the Jacobian | 12 / 20 | +0.04% |
| `direction` | A Gauss–Newton step with varying weights on the two residual groups | 20 / 20 | +1.65% |

The metric alone won 3 of 10 exploratory pairs. We then added the directional variant and checked all three strategies on fresh seeds 10–29. The table uses these 20 pairs and a common hypervolume reference point of (0.02, 0.02). The directional variant also reduced the best mean of the two objectives by a median 4.39% relative to baseline in these pairs. [All 30 seeds](../assets/pymoo-residuals.csv)

The directional variant is an experiment for grouped least squares. This local example uses pymoo 0.6.2 and is independent of the upstream proposal. Both calibration examples are synthetic. Their results do not establish a general advantage on other tasks.
