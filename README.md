# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[![Open the beam design notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb)
[![OptunaHub single-objective sampler](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub multi-objective sampler](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[![Paper](https://img.shields.io/badge/arXiv-2608.22862-b31b1b.svg)](https://arxiv.org/abs/2608.22862)
[中文](README.zh-CN.md)

**JANUS uses past evaluations to decide where to search next.** It estimates how individual errors respond to parameter changes and proposes candidates within the existing evaluation budget of CMA-ES or NSGA-II. It requires no offline training or gradients from the objective.

Both the single-objective and multi-objective samplers integrate with Optuna and are available on OptunaHub. [CMA-ES sampler](https://hub.optuna.org/samplers/janus/) · [NSGA-II sampler](https://hub.optuna.org/samplers/janus_moo/)

[Quick start](#quick-start) · [AI for Science](#ai-for-science) · [RSI research](#recursive-self-improvement-rsi) · [Results](#research-results) · [Method](#how-janus-works) · [Citation](#citation)

[![JANUS + CMA-ES (orange) and the CMA-ES baseline (teal) search the same space. They reach the target after 81 and 357 evaluations respectively.](assets/janus.gif)](examples/convergence.py)

**JANUS + CMA-ES reached the target in 81 evaluations. CMA-ES alone took 357.** In this 10-dimensional regularized least-squares example, the target is a gap of at most 0.001 above the known minimum. The animation shows seed 0. [Compare results across 21 seeds](#single-objective-convergence)

Each dot shows the first and tenth coordinates of a candidate. The larger dots mark each method’s best solution so far, scored using all ten parameters. The view zooms in on the known optimum at the intersection of the dashed lines.

## Quick start

From a checkout or the unpacked source release, run the CPU example with Optuna and NumPy. To install the library alone from a downloaded wheel, run `python -m pip install janus_optuna-0.2.0-py3-none-any.whl` in its directory.

```bash
python -m pip install .
python examples/beam_design.py
```

For a local notebook, install Matplotlib and open [beam_design.ipynb](examples/beam_design.ipynb) in Jupyter. In Colab you can upload the source archive `janus_optuna-0.2.0.tar.gz` to the runtime before running the notebook.

For single-objective optimization, install the optional PyTorch and EvoTorch backend.

```bash
python -m pip install ".[so]"
python examples/cooling.py
```

| Your objective returns | Sampler | Example |
| --- | --- | --- |
| A score to minimize or maximize | `JanusSampler` · CMA-ES | [Fit a cooling curve](examples/cooling.py) · [Shifted sphere](examples/single_objective.py) |
| Separate scores with a direction for each | `JanusMooCmixSampler` · NSGA-II | [Beam design](examples/beam_design.py) · [ZDT1-style search](examples/multi_objective.py) |

### Bring your own objective

Use the usual Optuna `trial.suggest_*` API. This runnable example fits a line to three observations. Replace the prediction with your model and the observations with your measurements.

```python
import numpy as np
import optuna
from janus_optuna import JanusSampler

def objective(trial):
    slope = trial.suggest_float("slope", -5.0, 5.0)
    offset = trial.suggest_float("offset", -2.0, 2.0)
    prediction = slope * np.array([0.0, 1.0, 2.0]) + offset
    errors = (prediction - np.array([1.0, 2.9, 5.1])) ** 2
    trial.set_user_attr("component_losses", errors.tolist())
    return float(errors.mean())

study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=200)
print(study.best_params, study.best_value)
```

- **Only have a scalar?** Omit `component_losses`. The repository sampler fits a local model to recent scores. If you have component losses, supply finite, nonnegative values in the same order on every trial. Square signed residuals first.
- **Competing objectives?** Return a tuple, set `directions` in `create_study` and read `study.best_trials`. The example below minimizes model error and maximizes a second score.
- **Search space.** Use at least two varying numerical parameters shared across trials. For single-objective studies, other parameters use the independent sampler. A categorical parameter in the shared multi-objective space leaves candidate generation to NSGA-II.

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

### OptunaHub

Both samplers are listed on OptunaHub. The registry and this repository ship independently. **Use the repository installation above for the v0.2.0 fixes**, including mixed-direction Pareto filtering and scalar-only CMA-ES infill. The registry entries document their own dependencies and verified Optuna versions. [Single-objective package](https://hub.optuna.org/samplers/janus/) · [Multi-objective package](https://hub.optuna.org/samplers/janus_moo/)

```bash
python -m pip install optunahub optuna numpy
```

```python
import optunahub

moo = optunahub.load_module(package="samplers/janus_moo")
sampler = moo.JanusMooCmixSampler(seed=0)
```

For the registry's single-objective sampler, install `torch` and `evotorch` and load `optunahub.load_module(package="samplers/janus").JanusSampler`.

## AI for Science

**Parameter inference.** Given five illustrative temperature readings, infer ambient temperature and a cooling time constant. A single simulation produces one squared error per timestamp. JANUS can use the full vector when selecting new parameters. [Cooling example](examples/cooling.py)

**Inverse design.** How can we reduce a cantilever’s mass without increasing tip deflection?

[![JANUS searches 300 beam designs. Teal points trace the current Pareto front and orange marks the lightest design under the deflection limit.](assets/beam_design.gif)](examples/beam_design.ipynb)

Vary the width and height of a rectangular cantilever from 0.5 to 2 times their original values, keeping material, length and load fixed. For relative width $w$ and height $h$, relative mass is $wh$ and relative tip deflection is $1/(wh^3)$. With deflection capped at its original value, the minimum relative mass is $2^{-2/3}$. That gives a theoretical maximum mass reduction of **37.0%** in this model.

After 300 evaluations, the selected design had **28.8% less mass** and **22.7% less tip deflection** than the original beam. Change the deflection limit in the notebook and pick another design from the same run. [Design notebook](examples/beam_design.ipynb) · [Compare against NSGA-II](#beam-design-comparison)

<details>
<summary>Published uses of Optuna and ideas for adapting JANUS</summary>

These studies used Optuna. The proposed JANUS objectives are starting points for new experiments.

| Domain | Published use of Optuna | Signal to try with JANUS |
| --- | --- | --- |
| Materials science | Tuning a graph network for organic material band gaps. [Study](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575) | Squared prediction errors on a fixed set of materials |
| Astrophysics | Estimating active galactic nuclei redshifts from images. [PICZL](https://doi.org/10.1051/0004-6361/202452361) | Validation losses by redshift bin |
| Thermal modeling | Calibrating building energy-balance coefficients. [Study](https://doi.org/10.1016/j.jobe.2025.114392) | Squared temperature residuals by observation time |

</details>

## Recursive self-improvement (RSI)

**Can JANUS get better at tuning its own search strategy?** This is an open research question. The current samplers adapt to observations within a study. The proposed experiment tests whether an update also improves the sampler’s ability to tune the next generation.

1. Use `JanusMooCmixSampler` to propose settings for another instance of itself. Vary how often JANUS proposes a candidate (`cmix_prob`) and how far it samples from the center (`cmix_sigma`).
2. Evaluate the configurations on the ZDT multi-objective test suite. Use the selected configuration to run the **tuner** in the next round.
3. Reserve the beam design problem for testing. Give the original and updated tuners the same starting configuration, paired seeds and equal evaluation budgets. Compare how much each tuner reduces the mass of the lightest feasible beam relative to the starting configuration. [Background on evaluating RSI](https://arxiv.org/abs/2610.27610)

## Reproduce the comparison

### Single-objective convergence

```bash
python -m pip install ".[examples]"
python -m examples.convergence
```

The [script](examples/convergence.py) runs seeds 0–20 and renders the scatter animation from seed 0. Each pair shares the same initial samples, bounds, CMA-ES implementation and budget of 400 evaluations per method. The baseline disables JANUS candidate replacement. These runs used Optuna 4.5.0, PyTorch 2.15.0 and EvoTorch 0.6.1 on CPU.

| Method | Runs reaching the target | Median evaluations to reach it |
| --- | ---: | ---: |
| JANUS + CMA-ES | 21/21 | 81 |
| CMA-ES | 20/21 | 338 |

The baseline run that missed the target counts as taking more than 400 evaluations. On this problem, JANUS reduced the median number of objective evaluations by **76%**. Wall-clock time also depends on the cost of evaluating the objective and generating candidates.

### Beam design comparison

```bash
python examples/beam_design.py --compare 10 --trials 300
```

The script runs each sampler on seeds 0–9 with the same objective, bounds, population size (32) and evaluation budget. JANUS uses `cmix_prob=0.05` after 100 warm-up trials. Each run scores the **lightest design with relative deflection ≤ 1**. Lower is better. The script prints every pair and reports missing feasible designs.

| Optuna 4.5.0 · Python 3.12 · NumPy 2.5.5 | Mean relative mass | Feasible runs |
| --- | ---: | ---: |
| NSGA-II | 0.69203 | 10/10 |
| JANUS + NSGA-II | 0.68935 | 10/10 |

JANUS found a lighter design in **3** pairs, tied in **3** and found a heavier design in **4**. The means are close. This score describes one decision on the front. The beam animation shows seed 0 and compares the selected beam with the original section.

## Research results

The paper evaluates JANUS (Jacobian-Aligned Newton-Unified Search) with several host optimizers. The **500-dimensional BBOB** comparison reports lower mean error than the CMA-ES host on **15 of 16 functions** at the same evaluation budget. [Experimental protocol and tables](https://arxiv.org/html/2608.22862v1#S5)

| Paper experiment | Reported result |
| --- | --- |
| BBOB at 30, 100 and 500 dimensions | 11, 15 and 15 wins out of 16 over the host, respectively. At 500 dimensions, best mean error on 13 of 16 functions in the NN-BBO/MetaBBO comparison. |
| 1,000-dimensional BBOB subset | 936× geometric-mean improvement over the host on this subset. |
| 1,135-dimensional UAV path planning | 12.8% lower mean cost than the strongest baseline. |
| 38 multi-objective tasks | 12 significant improvements and no significant regressions with SMS-EMOA / AGE-MOEA2. The Optuna implementation here uses NSGA-II. |

[Results overview](assets/results_dashboard.png) · [BBOB by function](assets/bbob_heatmap.png) · [Multi-objective ranks](assets/moo_rank_matrix.png) · [Path planning](assets/uav.png)

## How JANUS works

![JANUS estimates a Jacobian from past evaluations and uses it to generate candidates](assets/method.png)

1. **Estimate local sensitivity.** Fit a Jacobian $J$ over recent parameter vectors and their residuals. JANUS uses the square roots of consistent, nonnegative component losses. With only objective values, the default fallback is a linear fit for CMA-ES or a diagonal quadratic fit to direction-adjusted, scalarized values for NSGA-II.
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
