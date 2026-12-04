# JANUS · Jacobian-Aligned Newton-Unified Search

[![OptunaHub single-objective sampler](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub multi-objective sampler](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[![Paper](https://img.shields.io/badge/arXiv-2608.22862-b31b1b.svg)](https://arxiv.org/abs/2608.22862)
[中文导读](README.zh-CN.md)

**JANUS brings geometry-guided black-box optimization to Optuna for AI for Science.** A simulator run or model fit often produces a whole curve of errors before the objective reduces it to one score. JANUS uses how those errors changed across recent trials to estimate which parameter combinations to refine and which to explore. It learns from the current study, requires no offline training, and uses the host optimizer’s existing evaluation budget.

**Two JANUS samplers are available on OptunaHub.** Load either one and pass it to `optuna.create_study(sampler=...)`. Both registry entries list Optuna 4.5.0 as a verified version.

| What does one trial return? | OptunaHub package | How JANUS proposes candidates |
| --- | --- | --- |
| One score, such as a model’s error against observations | [`JanusSampler`](https://hub.optuna.org/samplers/janus/) | Adds a damped Gauss–Newton step and inverse-curvature samples to an EvoTorch CMA-ES population. |
| Multiple scores, such as mass and deflection | [`JanusMooCmixSampler`](https://hub.optuna.org/samplers/janus_moo/) | Adds inverse-curvature samples near the Pareto front. Optuna’s NSGA-II handles selection and survival. |

[AI for Science](#ai-for-science) · [Quick start](#quick-start-with-optunahub) · [Benchmark results](#benchmark-results) · [Method](#how-janus-works) · [Citation](#citation)

## AI for Science

Optuna already supports scientific workflows ranging from materials property prediction to astronomical inference. The studies below used **Optuna**. The last column shows how a researcher could formulate a JANUS trial in the same domain.

| Domain | Published use of Optuna | A candidate objective for JANUS |
| --- | --- | --- |
| Materials science | Researchers tuned a graph attention network to predict the band gaps of organic materials. [Computational Materials Science](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575) | Tune learning rate and regularization. Return validation error in eV and record squared errors for a fixed set of materials. |
| Astrophysics | The PICZL team used Optuna to tune a model that estimates active galactic nuclei redshifts from images. [Astronomy & Astrophysics](https://doi.org/10.1051/0004-6361/202452361) | Minimize redshift prediction error and record losses in fixed redshift bins to retain information about rare, distant sources. |
| Thermal modeling | Researchers used Optuna to calibrate energy-balance coefficients in a physics-informed model of buildings. [Journal of Building Engineering](https://doi.org/10.1016/j.jobe.2025.114392) | Fit thermal parameters to a temperature trace. Record an error at each observation time, as in the example below. |

For inverse problems, the component vector can come straight from the measurement process. For design problems with competing goals, return the objectives separately so that `study.best_trials` exposes the Pareto trade-offs. Use a fixed numerical search space with at least two varying parameters for geometry-guided sampling.

## Quick start with OptunaHub

### Fit a cooling curve with CMA-ES

Estimate the ambient temperature and cooling time constant from five illustrative temperature readings. The objective returns mean squared error. Recording each squared error also tells JANUS *when* the model misses the curve.

```bash
python -m pip install optuna optunahub numpy torch evotorch
```

```python
import numpy as np
import optuna
import optunahub

minutes = np.array([0, 2, 5, 10, 20])
observed_c = np.array([80.0, 66.2, 51.6, 36.9, 25.1])

def objective(trial):
    ambient_c = trial.suggest_float("ambient_c", 15.0, 30.0)
    tau_min = trial.suggest_float("tau_min", 2.0, 15.0)
    predicted_c = ambient_c + (observed_c[0] - ambient_c) * np.exp(-minutes / tau_min)
    squared_errors = (predicted_c - observed_c) ** 2
    trial.set_user_attr("component_losses", squared_errors.tolist())
    return float(squared_errors.mean())

janus = optunahub.load_module(package="samplers/janus")
study = optuna.create_study(direction="minimize", sampler=janus.JanusSampler(seed=0))
study.optimize(objective, n_trials=150)
print(study.best_params, study.best_value)
```

### Explore a design trade-off with NSGA-II

For a rectangular cantilever with fixed length, load and material, mass scales with width × height, while tip deflection scales with the inverse of width × height³. This example minimizes both quantities relative to a reference beam. It requires only `optuna`, `optunahub` and `numpy`.

```python
import optuna
import optunahub

def objective(trial):
    width = trial.suggest_float("relative_width", 0.5, 2.0)
    height = trial.suggest_float("relative_height", 0.5, 2.0)
    mass = width * height
    deflection = 1.0 / (width * height**3)
    trial.set_user_attr("component_losses", [mass, deflection])
    return mass, deflection

janus_moo = optunahub.load_module(package="samplers/janus_moo")
sampler = janus_moo.JanusMooCmixSampler(population_size=32, cmix_prob=0.05, seed=0)
study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
study.optimize(objective, n_trials=300)
print([trial.values for trial in study.best_trials])
```

### Run from a local checkout

```bash
git clone https://github.com/hongyuanyu/JANUS.git
cd JANUS
python -m pip install -e .
python examples/multi_objective.py
```

For single-objective studies, install the EvoTorch backend with `python -m pip install -e ".[so]"`, then run `python examples/single_objective.py`. A checkout provides the classes directly via `from janus_optuna import JanusSampler` or `from janus_optuna import JanusMooCmixSampler`. [Single-objective example](examples/single_objective.py) · [Multi-objective example](examples/multi_objective.py)

## Benchmark results

The JANUS paper evaluates the method on numerical benchmarks and a structured planning problem. The multi-objective results below use the research hosts named in the table. The OptunaHub multi-objective implementation uses NSGA-II. [Paper and experimental protocol](https://arxiv.org/abs/2608.22862)

| Evaluation | Reported result |
| --- | --- |
| BBOB at 30, 100 and 500 dimensions | Improves on the CMA-ES host on 11–15 of 16 functions, depending on dimension. At 500 dimensions, JANUS has the lowest mean error on 13 of 16 functions in the NN-BBO/MetaBBO comparison. |
| 1,000-dimensional BBOB subset | 936× geometric-mean improvement over the host on this subset. |
| 1,135-dimensional UAV path planning | 12.8% lower mean cost than the strongest baseline. |
| 38 multi-objective tasks | Improves SMS-EMOA / AGE-MOEA2 hosts on 12 tasks, with no statistically significant regressions reported. |

![JANUS results across BBOB, path planning and multi-objective benchmarks](assets/results_dashboard.png)

[Per-function BBOB cost ratios](assets/bbob_heatmap.png) · [Multi-objective mean ranks](assets/moo_rank_matrix.png) · [Path planning results](assets/uav.png)

## How JANUS works

![JANUS estimates a Jacobian from past evaluations and uses it to generate candidates](assets/method.png)

1. **Estimate local sensitivity.** Fit a Jacobian $J$ over recent parameter vectors and their residuals. In a single-objective study, supply a fixed-length list of nonnegative component losses on each trial. The implementation takes their square roots for the regression. The multi-objective sampler can also fit a diagonal quadratic model to scalarized objective values when components are unavailable.
2. **Refine a candidate.** The CMA-ES sampler forms a damped Gauss–Newton step $\Delta = -(J^\top J + \lambda I)^{-1} J^\top s$, where $s$ is the residual vector. It bounds the step before inserting the candidate into the population.
3. **Explore low-curvature directions.** The inverse of the damped curvature matrix gives more search variance to directions where the residuals change slowly. JANUS uses this metric to sample candidates for a fraction of the population. The host decides which candidates survive.

| Parameter | Default | Purpose |
| --- | --- | --- |
| `gn_window` | `"auto"` | Number of recent trials used to fit the single-objective Jacobian |
| `gn_ridge` | `1.0` | Ridge regularization for the fit |
| `gn_lambda` / `cmix_lambda` | `1.0` | Damping for the step or the exploration metric |
| `kappa` | `1.0` | Bound on the whitened Gauss–Newton step |
| `cmix_candidate_frac` | `0.4` | Fraction of CMA-ES offspring allocated to metric-guided exploration when active |
| `fuse_every` | `4` | Generations between updates to the single-objective Jacobian |
| `cmix_prob` | `0.02` | Probability of replacing an NSGA-II child with a JANUS candidate after warm-up |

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

This repository is distributed under the Apache License 2.0. JANUS builds on Optuna and EvoTorch. [License](LICENSE) · [Notice](NOTICE) · [Optuna](https://github.com/optuna/optuna) · [EvoTorch](https://evotorch.ai)
