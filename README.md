# JANUS: Jacobian-Aligned Newton-Unified Search

[![arXiv](https://img.shields.io/badge/arXiv-2608.22862-b31b1b.svg)](https://arxiv.org/abs/2608.22862)

**JANUS is a plug-and-play, training-free sampler that mines local Jacobian geometry from the search trace to guide black-box optimization** — one Gauss–Newton Jacobian drives both exploitation and exploration, improving CMA-ES / NSGA-II hosts on BBOB, high-dimensional UAV path planning, and multi-objective tasks.

📄 **Paper:** [arXiv:2608.22862](https://arxiv.org/abs/2608.22862)

<p align="center">
  <img src="assets/method.png" alt="JANUS method overview" width="90%">
</p>

Population optimizers (CMA-ES, DE, NSGA-II, …) drive search mainly through *scalar or rank-based* selection signals: a signal says one candidate beat another, but not the local *direction* responsible for the improvement. JANUS recovers this missing local geometric signal **without replacing the host optimizer**. It estimates a local Jacobian $J$ from the recent evaluation trace, and the *same* $J$ yields:

- **Exploit** — a damped Gauss–Newton / Levenberg–Marquardt step
  $\Delta = -(J^\top J + \lambda I)^{-1} J^\top s$, bounded-injected into the population;
- **Explore** — a trace-preserving inverse-curvature metric
  $T = (J^\top J + \lambda I)^{-1}$ that shapes a few extra, geometry-guided candidates.

The host keeps full control of selection, survival, covariance adaptation, and step-size control. Unlike MetaBBO methods, **JANUS needs no offline training and no task distribution** — it estimates geometry on the fly from the current run alone.

## Highlights

Under same-protocol comparisons (see the paper):

- Improves the CMA-ES host on **11–15 / 16** BBOB functions across $d \in \{30, 100, 500\}$.
- Beats NN-BBO / MetaBBO baselines on **13 / 16** functions at $d{=}500$ **with no training cost**, and gives a **936× geometric-mean** improvement over the host on a $d{=}1000$ BBOB subset.
- Best mean cost on **1135-dimensional UAV path planning** ($-12.8\%$ vs. the strongest baseline).
- Improves SMS-EMOA / AGE-MOEA2 hosts on **12 / 38 multi-objective tasks with zero significant regressions**.

<p align="center">
  <img src="assets/results_dashboard.png" alt="JANUS results overview" width="85%">
</p>
<p align="center"><em>At a glance: BBOB wins over the CMA-ES host by dimension (A), 1135-D UAV path planning (B), and average MOO rank vs. the host on low- and many-objective tasks — lower is better (C). Red = JANUS-augmented.</em></p>

### BBOB — per-function improvement over the CMA-ES host

<p align="center">
  <img src="assets/bbob_heatmap.png" alt="BBOB per-function ratio heatmap" width="95%">
</p>
<p align="center"><em>Ratio of JANUS cost to the CMA-ES host per function and dimension (blue &lt; 1 = JANUS better). The gains widen as dimension grows — geometry helps most where scalar selection signals are weakest.</em></p>

### Multi-objective — average rank vs. host and MOEA baselines

<p align="center">
  <img src="assets/moo_rank_matrix.png" alt="MOO average-rank matrix" width="95%">
</p>
<p align="center"><em>Mean rank across problems (lower is better). JANUS-augmented SMS-EMOA / AGE-MOEA2 lead on both low- and many-objective suites, without touching NSGA-II/SMS-EMOA selection.</em></p>

### High-dimensional UAV path planning (1135-D)

Recovered flight paths across four terrains (cost in parentheses; red = JANUS). Each spline is a **1135-dimensional** decision vector, and JANUS finds the lowest-cost route on every terrain — threading valleys, clearing ridges, and skirting the threat field.
**Convergence.** On the same problem, JANUS drives the best-so-far cost below every baseline — including its own GN-CMA host — and keeps improving where the others stall:

<table align="center">
    <td><img src="assets/uav.png"  alt="UAV terrain 1"  width="100%"></td>
</table>

## Installation

```bash
# Multi-objective sampler only (optuna + numpy):
pip install janus-optuna

# With the single-objective CMA-ES backend (torch + evotorch):
pip install "janus-optuna[so]"
```

Or from source:

```bash
git clone https://github.com/hongyuanyu/JANUS.git
cd JANUS
pip install -e ".[so]"
```

**Requirements**

| Sampler | Requires |
|---|---|
| `JanusMooCmixSampler` (multi-objective) | `optuna>=3.0`, `numpy` |
| `JanusSampler` (single-objective) | + `torch`, `evotorch` |

Importing the package never fails if `torch`/`evotorch` are missing; the single-objective sampler raises a clear error only if you actually construct it without the backend.

## Quick start

### Single-objective

```python
import numpy as np
import optuna
from janus_optuna import JanusSampler

def objective(trial):
    x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(10)])
    residuals = (x - 0.5) ** 2
    # Optional: expose a residual/component vector so JANUS can estimate J directly.
    trial.set_user_attr("component_losses", residuals.tolist())
    return float(residuals.sum())

study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=300)
print(study.best_value)
```

### Multi-objective

```python
import optuna
from janus_optuna import JanusMooCmixSampler

sampler = JanusMooCmixSampler(population_size=50, seed=0, cmix_prob=0.05)
study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
study.optimize(objective, n_trials=400)
print(len(study.best_trials))  # Pareto-optimal trials
```

Runnable versions are in [`examples/`](examples/).

## The `component_losses` signal (optional but recommended)

If your objective decomposes into components $f(x) = \tfrac{1}{m}\sum_i r_i(x)$ (e.g. per-term losses, per-objective values, squared residuals), expose the residual vector on each trial:

```python
trial.set_user_attr("component_losses", [r_1, r_2, ..., r_m])
```

JANUS then estimates the local Jacobian **directly from these residuals**, which is where its geometric signal is sharpest. If you don't provide it, JANUS falls back to a local linear / quadratic fit on the recent window of scalar objective values — still useful, just a coarser metric.

## How it works

```
recent (x, s) trace  ──►  local Jacobian J  ──┬──►  EXPLOIT:  x_b + t·Δ,   Δ = -(JᵀJ+λI)⁻¹ Jᵀ s   (bounded injection)
                                              │
                                              └──►  EXPLORE:  x ~ N(mean, σ²·trace_norm( (JᵀJ+λI)⁻¹ ))
```

One estimated Jacobian, two uses. The exploration metric reuses the `JᵀJ` computed during exploit assembly the same generation, so there is no extra Jacobian estimation cost. The host optimizer still owns everything else.

Key hyperparameters (all have sensible dimension-robust defaults):

| Symbol | Default | Meaning |
|---|---|---|
| `gn_window` | `auto` | Sliding window of recent `(x, s)` pairs for Jacobian regression |
| `gn_ridge` | `1.0` | Ridge regularization for residual-gradient regression |
| `gn_lambda` / `cmix_lambda` | `1.0` | Levenberg–Marquardt damping |
| `kappa` | `1.0` | Bounded-injection clip factor (whitened step ‖z‖ ≤ κ√d) |
| `cmix_candidate_frac` | `0.4` | Fraction of offspring drawn from the JANUS exploration metric |
| `fuse_every` | `4` | Generations between Jacobian re-estimation |
| `cmix_prob` (MOO) | `0.02` | Probability a child is replaced by JANUS infill |

## Citation

If you use JANUS, please cite:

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

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). JANUS builds on [Optuna](https://github.com/optuna/optuna) and [EvoTorch](https://evotorch.ai), which are distributed under their own licenses.
