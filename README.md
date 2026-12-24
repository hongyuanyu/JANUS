# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[中文](README.zh-CN.md) · [Paper](https://arxiv.org/abs/2608.22862) · [Benchmarks](benchmarks/README.md) · [Changelog](CHANGELOG.md)

**JANUS is a derivative-free optimizer that learns even from unsuccessful trials.** It fits a local model to recent evaluations and uses it to propose both a correction and new directions to explore. These candidates take existing slots in the population, so the evaluation budget stays fixed.

[![JANUS in orange and CMA-ES in teal approach the same optimum on a 10-dimensional least-squares problem.](assets/janus.gif)](examples/convergence.py)

On this 10-dimensional least-squares problem, **JANUS took 41 evaluations and CMA-ES took 357** to get within 0.001 of the minimum. These are medians over [21 paired runs](assets/janus-seeds.csv) with JANUS 0.4.0. The animation shows seed 0. [Reproduce the comparison](benchmarks/README.md#search-replays)

## Quick start

Install from GitHub with `python -m pip install git+https://github.com/hongyuanyu/JANUS.git` or run `python -m pip install .` in a checkout.

Fit a sensor's gain and offset to three reference measurements. Return one signed error per measurement.

```python
import numpy as np
from janus_opt import minimize

def residuals(x):
    gain, offset = x
    readings = np.array([0.0, 1.0, 2.0])
    return gain * readings + offset - [1.0, 3.0, 5.0]

result = minimize(residuals, bounds=[(-5, 5)] * 2, max_evals=100, target=1e-10, seed=0)
print(result.x)  # [2. 1.]
```

`minimize` accepts a scalar loss or a vector of residuals. For a vector it minimizes the sum of squares. Keep the signs if you can. Predictions of 98 and 102 are equally far from 100, but the errors −2 and +2 call for opposite corrections.

[Starting points, callbacks and batches](docs/minimize.md) · [Working with residuals](docs/residuals.md)

## How JANUS works

With signed residuals, JANUS estimates how each error responds to changes in the parameters. It can take a step in the directions already sampled, even when there are fewer trials than parameters. Once the samples span the search space, the Jacobian also guides exploration. For scalar scores, JANUS fits the loss directly.

[![JANUS fits a Jacobian, proposes candidates and returns the observed errors to the next fit.](assets/how_janus_works.gif)](examples/how_janus_works.py)

[100-D search in 3D](assets/search_3d.gif) · [Local model](docs/projected-model.md) · [Derivation of a residual step](docs/theory.md)

## Examples

| Task | Entry point |
| --- | --- |
| Fit a color correction matrix in batches | [NumPy](examples/batch_calibration.py) · [Ray Tune](docs/residuals.md#ray-tune) |
| [Estimate cooling parameters](docs/ai-for-science.md) | [Optuna with CMA-ES](examples/cooling.py) · [OptunaHub](https://hub.optuna.org/samplers/janus/) |
| Trade off beam mass and deflection | [Optuna with NSGA-II](examples/beam_design.py) · [Colab](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb) · [OptunaHub](https://hub.optuna.org/samplers/janus_moo/) |
| Evaluate on measured data | [Camera calibration and curve fitting](benchmarks/README.md#measured-data) · [Drone localization](benchmarks/flight/README.md) |

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@article{yu2026janus,
  title   = {JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization},
  author  = {Yu, Hongyuan and Xu, Pufan and Yi, Jiaojiao and Tian, Yiding and
             Sun, Mingrui and Lu, Jiayuan and Wen, Changyuan},
  journal = {arXiv preprint arXiv:2608.22862},
  year    = {2026},
}
```

</details>

[Apache License 2.0](LICENSE) · [Notice](NOTICE)
