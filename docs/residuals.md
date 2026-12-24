# Using signed residuals with JANUS

[中文](residuals.zh-CN.md) · [README](../README.md)

A red channel target of 100 gives predictions of 98 and 102 the same squared error of 4. The residuals are −2 and +2. Preserving their signs lets JANUS estimate how each parameter moves each error. It fits this Jacobian from past evaluations without calling the simulator again.

## Choose the feedback

| What the objective produces | `janus_opt.minimize` | Optuna trial |
| --- | --- | --- |
| A scalar loss | Return the loss directly. | Return the score. |
| Signed errors | Return the vector. JANUS minimizes its sum of squares. | Store `signed_residuals` and return the score. |
| Nonnegative squared errors | Return their square roots. | Store `component_losses` and return the score. |

Keep the vector length, order and units fixed across evaluations. A color chart can use patch order and then RGB channel order. If you know the error signs, preserve them. An array of squared errors passed as residuals would be squared a second time.

For continuous variables, a signed fit can propose a correction from the first complete population. In sequential search a new best score can trigger another correction within the same generation. For scalar losses JANUS estimates a local quadratic when there is enough data.

[Direct optimization](minimize.md) · [Local model](projected-model.md) · [Benchmarks](../benchmarks/README.md)

## Optuna

In the [cooling example](../examples/cooling.py), a single simulation gives a temperature prediction at every measurement time. Inside the objective, record the errors before averaging them.

```python
errors = predicted - observed
trial.set_user_attr("signed_residuals", errors.tolist())
return float((errors**2).mean())
```

Use `optuna.create_study(sampler=JanusSampler(seed=0))` for [one objective](../examples/single_objective.py). For [multiple objectives](../examples/multi_objective.py), use `JanusMooCmixSampler` and pass one direction per objective. Import both samplers from `janus_optuna`. The objective values still determine Pareto survival.

The [single-objective](https://hub.optuna.org/samplers/janus/) and [multi-objective](https://hub.optuna.org/samplers/janus_moo/) packages on OptunaHub are released separately. Follow the installation instructions on the corresponding registry page.

## Ray Tune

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

Residuals can appear in logs and checkpoints. Report only the errors needed for calibration.

## pymoo

```bash
python -m pip install ".[pymoo]"
python -m examples.pymoo_residuals --start-seed 10 --runs 20
```

The [ask/tell example](../examples/pymoo_residuals.py) fits shared RGB gains and a black level under two illuminants. Each evaluation returns two mean squared errors in `F` and 144 signed errors in `signed_residuals`. SMS-EMOA uses the two objectives for survival. After three generations, JANUS replaces at most one offspring per generation. Every run uses 12 generations of 24 evaluations.
