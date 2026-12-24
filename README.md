# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[![Open the beam design notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb)
[![OptunaHub single-objective sampler](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub multi-objective sampler](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[![Paper](https://img.shields.io/badge/arXiv-2608.22862-b31b1b.svg)](https://arxiv.org/abs/2608.22862)
[中文](README.zh-CN.md)

**JANUS uses past evaluations to decide where to search next.** It estimates how individual errors respond to parameter changes and proposes candidates within the evaluation budget of CMA-ES or NSGA-II. Both samplers are available on OptunaHub and need no offline training or objective gradients.

[Quick start](#quick-start) · [3D search](#a-100-dimensional-search-in-3d) · [How it works](#how-janus-works) · [Results](#research-results) · [AI for Science](docs/ai-for-science.md) · [RSI proposal](docs/rsi.md) · [Citation](#citation)

[![JANUS (orange) and the CMA-ES baseline (teal) search the same space. They reach the target after 81 and 357 evaluations respectively.](assets/janus.gif)](examples/convergence.py)

**JANUS reached the target in 81 evaluations. CMA-ES took 357.** Both methods optimized the same 10-dimensional regularized least-squares problem (seed 0). The plot shows coordinates 1 and 10. The target is an objective value within 0.001 of the known minimum across all ten dimensions. [Compare 21 paired runs](#single-objective-convergence)

## Quick start

Install `python -m pip install ".[so]"` from the project root to minimize a function with a fixed evaluation budget.

```python
from janus_optuna import minimize

result = minimize(lambda x: [x[0] + x[1] - 3, x[0] - x[1] - 1],
                  bounds=[(-5, 5), (-5, 5)], max_evals=100, seed=0)
print(result.x, result.fun, result.nfev)
```

Return a scalar to minimize it directly, or a vector of signed errors to minimize its sum of squares. This example converges near `[2, 1]`. JANUS chooses the local model, damping and update interval automatically. [Residuals guide](docs/residuals.md) · [Local model](docs/projected-model.md) · [0.3.7 benchmarks](benchmarks/feedback.md)

The animations show the [earlier implementation](https://github.com/hongyuanyu/JANUS/tree/1bd04f8c233b4291ab9a955abcdda2d1552b54e2). Search trajectories and evaluation counts can differ with the current defaults.

From the repository root or unpacked source release, choose a sampler and run an example.

| Goal | Install | Sampler | Example |
| --- | --- | --- | --- |
| Multiple objectives | `python -m pip install .` | `JanusMooCmixSampler` | [Beam design](examples/beam_design.py) · [ZDT1](examples/multi_objective.py) |
| Single objective | `python -m pip install ".[so]"` | `JanusSampler` | [Cooling curve](examples/cooling.py) · [Shifted sphere](examples/single_objective.py) |

Run `python examples/beam_design.py` with Optuna and NumPy, or `python examples/cooling.py` with the NumPy-based cmaes backend. [Explore both examples](docs/ai-for-science.md)

<details>
<summary>Use your own Optuna objective</summary>

If you already have an Optuna objective, set the sampler in `optuna.create_study`. This single-objective example fits a line to three observations.

```python
import numpy as np
import optuna
from janus_optuna import JanusSampler

def objective(trial):
    slope = trial.suggest_float("slope", -5.0, 5.0)
    offset = trial.suggest_float("offset", -2.0, 2.0)
    prediction = slope * np.array([0.0, 1.0, 2.0]) + offset
    errors = prediction - np.array([1.0, 2.9, 5.1])
    trial.set_user_attr("signed_residuals", errors.tolist())
    return float((errors**2).mean())

study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=200)
print(study.best_params, study.best_value)
```

- **Errors.** Prefer `signed_residuals` when signs are available. Use `component_losses` for nonnegative terms. Keep vector length and order fixed. With only a scalar score, return it directly.
- **Search space.** Share at least one varying numerical parameter for single-objective optimization or two for multi-objective infill. The single-objective sampler draws other parameters independently. A shared categorical parameter leaves multi-objective candidate generation to NSGA-II.

For multiple objectives, return a tuple and specify one direction per value. This example minimizes error and maximizes a second score.

```python
import optuna
from janus_optuna import JanusMooCmixSampler

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    error = x**2 + y**2
    score = x + y
    return error, score

sampler = JanusMooCmixSampler(population_size=32, seed=0)
study = optuna.create_study(directions=["minimize", "maximize"], sampler=sampler)
study.optimize(objective, n_trials=300)
print(len(study.best_trials))
```

</details>

<details>
<summary>Install a wheel or load a sampler from OptunaHub</summary>

Install the local single-objective wheel with `python -m pip install "janus_optuna-0.3.7-py3-none-any.whl[so]"`. The [single-objective](https://hub.optuna.org/samplers/janus/) and [multi-objective](https://hub.optuna.org/samplers/janus_moo/) OptunaHub packages are released independently.

```bash
python -m pip install optunahub optuna numpy
```

```python
import optunahub

moo = optunahub.load_module(package="samplers/janus_moo")
sampler = moo.JanusMooCmixSampler(seed=0)
```

For the registry's single-objective sampler, install `torch` and `evotorch` and load `optunahub.load_module(package="samplers/janus").JanusSampler`.

</details>

## A 100-dimensional search in 3D

Both methods start with the same 17 samples (seed 0). JANUS reached a gap of 0.001 in **341 evaluations** and CMA-ES in **2,523**. The shared path is blue, JANUS is orange and CMA-ES is teal.

[![The rotating 3D paths appear beside the best objective gap, a grid of 100 parameter errors for each best solution, and the 17 candidates ranked by gap for each method.](assets/search_3d.gif)](examples/search_3d.py)

At generation 21, **91 of 100** parameters in the best JANUS solution were within 0.01 of their optimal values, compared with **4** for CMA-ES. Only one JANUS candidate met the objective target that generation. By generation 106, **all 17** did.

<details>
<summary>Read the plots and reproduce the 3D search</summary>

The paths connect each generation’s best solution so far. The [script](examples/search_3d.py) scales parameter errors so their squared norm equals the objective gap, then fits a single PCA to all 5,100 evaluations. The first three axes explain 42.9% of the variance. The camera rotates around those fixed axes.

The blue sphere shows the projected target. All three panels on the right use all 100 dimensions.

- **Top.** The dashed line marks the target gap. A projected point inside the sphere can still miss it.
- **Middle.** Each tile tracks one parameter of the best solution. The tolerance of 0.01 spans 1% of the parameter range. The count can fall when the best solution changes.
- **Bottom.** Candidates are ranked by gap within each method. Filled markers meet the target. The scale is linear below the dashed line and logarithmic above. The known optimum is used only for analysis.

```bash
python -m pip install ".[examples]"
python -m examples.search_3d
```

The layout draws on the visualizations in Architect Labs’ [Redwood](https://architectlabs.com/blog/redwood) and [Frostbite](https://architectlabs.com/blog/frostbite) articles.

</details>

## How JANUS works

Watch the 100-dimensional search one evaluation at a time. In generations **13, 17 and 21**, JANUS refits a local Jacobian to propose one refinement (orange) and seven exploration samples (blue). CMA-ES supplies the other nine candidates.

[![A replay of JANUS fitting a Jacobian, generating candidates and returning their scores to the search history. The orange squares mark evaluations 205, 273 and 341.](assets/how_janus_works.gif)](examples/how_janus_works.py)

<details>
<summary>Read the replay, see the equations and tune sampler parameters</summary>

The replay pauses at each new fit and its first evaluation. Between fits, JANUS reuses the previous metric for seven exploration samples and CMA-ES supplies ten candidates. The budget stays at **17 evaluations per generation**.

Each residual tile averages 10 components over one generation. Each Jacobian tile shows the signed mean of a 10 × 10 block. The solver uses the full matrix. Install the examples with `python -m pip install ".[examples]"` and run `python -m examples.how_janus_works` to regenerate the [replay](examples/how_janus_works.py). [Static diagram](assets/method.png)

1. **Estimate local sensitivity.** Fit a Jacobian $J$ over recent parameter vectors and their residuals. JANUS uses the square roots of consistent, nonnegative component losses. For scalar scores, JANUS uses a local quadratic on continuous variables, with a linear fallback. With NSGA-II it uses a diagonal quadratic on direction-adjusted, scalarized values.
2. **Refine a candidate.** The CMA-ES sampler forms a damped Gauss–Newton step $\Delta = -(J^\top J + \lambda I)^{-1} J^\top s$, where $s$ is the residual vector. It bounds the step before inserting the candidate into the population.
3. **Explore low-curvature directions.** The inverse of the damped curvature matrix gives more search variance to directions where the residuals change slowly. JANUS uses this metric to sample candidates for a fraction of the population. The host decides which candidates survive.

| Parameter | Default | Purpose |
| --- | --- | --- |
| `gn_window` | `"auto"` | Number of recent trials used to fit the single-objective Jacobian |
| `gn_ridge` | `1.0` | Ridge regularization for the fit |
| `gn_lambda` / `cmix_lambda` | `"auto"` | Scale damping with the curvature and residual fit error |
| `kappa` | `1.0` | Bound on the whitened Gauss–Newton step |
| `cmix_candidate_frac` | `"auto"` | Reserve 40% for metric samples with consistent residuals, none for scalar scores |
| `fuse_every` | `"auto"` | Refit each generation with enough residual or continuous scalar data, every four otherwise |
| `cmix_prob` | `0.02` | Probability of replacing an NSGA-II child with a JANUS candidate after warm-up |

</details>

## Research results

### What changed in 0.3.7

JANUS fits one local model per generation. When a correction sets a new best score, JANUS uses the observed change in signed errors to refine the next proposal. Corrections share the population budget with exploration. [Derivation](docs/theory.md) · [Paired runs](benchmarks/feedback.md)

| Task | Evaluation budget | JANUS 0.3.7 | Comparison |
| --- | --- | ---: | --- |
| [MINPACK](benchmarks/feedback.md), solved | Up to 200 × dimension | **765/840** | 649/840 with 0.3.5, **31.1% fewer total calls** with 0.3.7 |
| [Camera calibration](benchmarks/real_world/results/bal_summary.csv), 144 parameters | 144 calls | **4.823 px** | 10.084 CMA-ES, 9.614 DFO-LS, 4.632 sparse TRF |
| [Drone localization](benchmarks/flight/results/summary.csv), 63 parameters | 630 calls per window | **0.593 m** | 1.204 CMA-ES, 0.578 DFO-LS, 0.578 TRF |

The last two rows show held-out reprojection RMSE and mean 3D positioning RMSE over 21 recorded flights. JANUS uses signed errors and CMA-ES receives their sum of squares. With scalar feedback alone, both JANUS versions solved 433/960 BBOB cases. [Data, protocols and solver trade-offs](benchmarks/README.md)

### Single-objective convergence

On the 10-dimensional example, JANUS reduced the median number of evaluations to target by **76%** across 21 seeds. [Compare beam designs](docs/ai-for-science.md#beam-design-comparison)

| Method | Runs reaching the target | Median evaluations to reach it |
| --- | ---: | ---: |
| JANUS | 21/21 | 81 |
| CMA-ES | 20/21 | 338 |

<details>
<summary>Reproduce the 21 paired runs</summary>

```bash
python -m pip install ".[examples]"
python -m examples.convergence
```

The [script](examples/convergence.py) runs seeds 0–20 and renders the scatter animation from seed 0. Each pair shares the same initial samples, bounds, CMA-ES implementation and budget of 400 evaluations per method. The baseline disables JANUS candidate replacement. These runs used Optuna 4.5.0, PyTorch 2.15.0 and EvoTorch 0.6.1 on CPU.

The run that missed the target counts as taking more than 400 evaluations. Wall-clock time also depends on the cost of evaluating the objective and generating candidates.

</details>

### Search with an integer variable

On [SphereInt](https://github.com/EvoConJP/CMA-ES_with_Margin#demonstration), both methods start with the same 48 samples. In the replay (seed 1), the integer coordinate settles at 1 for CMA-ES. JANUS first samples 0 in generation 10.

[![CMA-ES on the left and JANUS on the right. Open circles show proposals before rounding and filled circles mark evaluated points.](assets/sphere-int.gif)](assets/sphere-int.gif)

With 180 evaluations per run, **JANUS reached a loss of 1e-4 or less in 16 of 20 paired runs, compared with 12 for CMA-ES.** The objective rounds the second coordinate and returns the residuals `(x, round(z))` to the continuous [JANUS wrapper](https://github.com/CyberAgentAILab/cmaes/pull/237). The dashed ellipse shows the underlying CMA-ES Gaussian.

[Reproduce the comparison](examples/sphere_int.py) · [Results by seed](assets/sphere-int-seeds.csv)

### Curve fitting with pycma and cmaes

How many evaluations does it take to recover the amplitude and rate of an exponential decay? These two proposed integrations use nine residuals per evaluation. In each replay, blue is the library's native CMA-ES and orange is JANUS. Select a replay to enlarge it.

| [pycma · PR #404](https://github.com/CMA-ES/pycma/pull/404) | [cmaes · PR #237](https://github.com/CyberAgentAILab/cmaes/pull/237) |
| --- | --- |
| [![pycma search and median best loss for an exponential decay fit](assets/pycma-decay.gif)](assets/pycma-decay.gif) | [![cmaes search and median best loss for an exponential decay fit](assets/cmaes-decay.gif)](assets/cmaes-decay.gif) |
| CMA-ES **240** · JANUS **205** evaluations | CMA-ES **255** · JANUS **210** evaluations |

The scatter plots follow seed 1. The counts are medians over 20 paired seeds, measured at the end of the first generation with a sum of squared residuals at or below 1e-6. All runs reached this target within 300 evaluations.

### Paper benchmarks

The [paper](https://arxiv.org/html/2608.22862v1#S5) evaluates JANUS (Jacobian-Aligned Newton-Unified Search) with several host optimizers at equal evaluation budgets.

| Paper experiment | Reported result |
| --- | --- |
| BBOB at 30, 100 and 500 dimensions | 11, 15 and 15 wins out of 16 over the host, respectively. At 500 dimensions, best mean error on 13 of 16 functions in the NN-BBO/MetaBBO comparison. |
| 1,000-dimensional BBOB subset | 936× geometric-mean improvement over the host on this subset. |
| 1,135-dimensional UAV path planning | 12.8% lower mean cost than the strongest baseline. |
| 38 multi-objective tasks | 12 significant improvements and no significant regressions with SMS-EMOA / AGE-MOEA2. The Optuna implementation here uses NSGA-II. |

[Results overview](assets/results_dashboard.png) · [BBOB by function](assets/bbob_heatmap.png) · [Multi-objective ranks](assets/moo_rank_matrix.png) · [Path planning](assets/uav.png)

## Citation

```bibtex
@article{yu2026janus,
  title   = {JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization},
  author  = {Yu, Hongyuan and Xu, Pufan and Yi, Jiaojiao and Tian, Yiding and
             Sun, Mingrui and Lu, Jiayuan and Wen, Changyuan},
  journal = {arXiv preprint arXiv:2608.22862},
  year    = {2026},
}
```

## License

This repository is distributed under the Apache License 2.0. JANUS builds on Optuna and [cmaes](https://github.com/CyberAgentAILab/cmaes). Earlier versions used EvoTorch. [License](LICENSE) · [Notice](NOTICE) · [Optuna](https://github.com/optuna/optuna) · [EvoTorch](https://evotorch.ai)
