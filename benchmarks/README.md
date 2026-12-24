# JANUS benchmarks

## Choosing a solver with a limited evaluation budget

JANUS 0.3.7 reuses a vector of signed errors from each model call. The [projected model](../docs/projected-model.md) can take a step before it identifies every parameter direction. A strict improvement permits a further correction within the current generation. [Theory](../docs/theory.md) · [Changes since 0.3.5](feedback.md)

| Dataset and measure | Budget per run | JANUS | CMA-ES | DFO-LS | Dense TRF |
| --- | --- | ---: | ---: | ---: | ---: |
| [BAL](real_world/results/bal_summary.csv), held-out RMSE in pixels ↓ | 144 | 4.823 | 10.084 | 9.614 | 10.084 |
| [4TU](flight/results/summary.csv), mean flight RMSE in meters ↓ | 630 per window | 0.593 | 1.204 | 0.578 | 0.578 |
| [NIST](real_world/results/nist_summary.csv), within 1% of certified sum of squares ↑ | 100 × dimension | 67.8% | 42.8% | 97.2% | 97.2% |

Each evaluation uses all training observations. JANUS, DFO-LS and trust-region reflective least squares (TRF) receive residual vectors. CMA-ES receives the sum of squares. Finite differences count against the budget. These comparisons measure evaluation efficiency. For inexpensive models, numerical fitting overhead can dominate [elapsed time](flight/results/timings.csv).

- **Camera calibration.** The [Dubrovnik data](https://grail.cs.washington.edu/projects/bal/dubrovnik.html) supply 16 cameras with fixed landmarks. Fit 144 parameters on 1,024 observations and score on 41,851 held-out observations. JANUS halved training loss after a median 47 calls across ten seeds. Dense TRF and DFO-LS took 146 calls. TRF with a supplied camera sparsity pattern took 11 calls and reached 4.632 px at 144 calls. [Protocol and reproduction](real_world/README.md)
- **Offline drone localization.** Fit 21 three-dimensional positions per window to [4TU UWB measurements](https://doi.org/10.4121/14827680.v1). Use motion capture only for scoring. The primary comparison covers 100 windows from 21 flights without a data-quality flag. Take the median across five seeds for each flight, then average across flights. JANUS had lower error than CMA-ES on [all 21 flights](flight/results/long_by_flight.csv) at 630 calls. At 6,300 calls per window the means were 0.578 and 0.623 m. [Protocol and reproduction](flight/README.md)
- **Curve fitting.** Run both starting points on 18 observed-data [NIST models](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), with ten seeds for stochastic methods. For these two- to nine-parameter fits, specialized least-squares solvers were more reliable. [Per-model scores](real_world/results/nist_by_problem.csv)

For scalar feedback alone, the [0.3.5 and 0.3.7 BBOB runs](results/v037/bbob) matched on all 960 cases. This comparison uses the standalone solver. Each upstream integration has its own defaults and evaluation protocol.

## Version history

[0.3.7 feedback and exploration](feedback.md) · [0.3.5 unified local model](projection.md) · [0.3.4 residual search](low-rank.md) · [0.3.3 joint exploration](joint-search.md) · [0.3.2 adaptive restarts](restarts.md) · [See the 0.3.1 BBOB, MINPACK and regression results.](validation.md)

## JANUS 0.3.0 default settings

Compare the public Optuna sampler against [the 0.2.0 NumPy implementation](https://github.com/hongyuanyu/JANUS/tree/00b348c301ddd93e4de44dec3df05753a8c9c010) with the same per-task budgets. Both use `JanusSampler(seed=seed)`. These are local synthetic tests. They do not measure camera hardware, flight performance or the separate pycma PR.

## Results

[Paired summary](results/summary.csv) · [0.2 runs](results/baseline_020.csv) · [0.3 runs](results/janus_030.csv)

Each row has 20 paired seeds, 1601–1620. The script verifies identical initial points, budgets and thresholds. Screening used other seeds from the same task families. Each hit means at least one point met the threshold in the budget. First-hit medians include misses as infinity. A dash indicates fewer than half of the runs hit the target. The last column counts pairs in which 0.3 found a strictly lower best error by the end of the budget.

| Task | Calls | Target | Hits 0.2 | Hits 0.3 | Median calls 0.2 → 0.3 | Lower error |
|---|---:|---:|---:|---:|---:|---:|
| RGB matrix | 260 | 1e-5 | 0 | 20 | — → 51 | 20 |
| RGB ×0.001 | 260 | 1e-5 | 0 | 20 | — → 51 | 20 |
| RGB ×1000 | 260 | 1e-5 | 20 | 20 | 161 → 51 | 20 |
| Saturated RGB | 260 | 1e-5 | 0 | 20 | — → 71 | 20 |
| Noisy RGB | 260 | 1e-4 | 0 | 20 | — → 51 | 20 |
| Ellipsoid, signed | 420 | 1e-4 | 0 | 20 | — → 73 | 20 |
| Paired Rosenbrock, signed | 650 | 1e-2 | 0 | 19 | — → 496 | 20 |
| Nonnegative components | 240 | 1e-3 | 2 | 20 | — → 41 | 20 |
| Sphere, scalar | 350 | 1e-4 | 0 | 20 | — → 41 | 20 |
| Log-scale variables | 250 | 1e-3 | 0 | 20 | — → 55 | 20 |
| Rotated ellipsoid, scalar | 700 | 1e-2 | 0 | 0 | — → — | 15 |
| Paired Rosenbrock, scalar | 700 | 1e-2 | 0 | 0 | — → — | 13 |
| Multimodal, scalar | 500 | 1 | 0 | 0 | — → — | 15 |
| Underdetermined linear fit | 320 | 1e-5 | 15 | 20 | 253 → 71 | 20 |

The three RGB scales reuse one problem. The same unscaled sum of squares determines all three thresholds. The noisy case reports the lowest noise-free error among evaluated points, with independent Gaussian noise of standard deviation 0.001 per observation used during search. The component example uses the gap to its known minimum. Other targets apply to the sum of squares. See [the task definitions](compare_defaults.py).

The scalar rotated ellipsoid, valley and multimodal tests remain difficult. Both versions missed all three thresholds. Across these 60 cases 0.3 obtained higher final errors in 17 pairs. A vector of signed residuals can convey information that a scalar fit cannot recover. This suite emphasizes small continuous problems with structure. It does not establish a universal success rate.

### Multi-objective check

With `python examples/beam_design.py --compare 30 --trials 300`, every run produced a feasible beam. [Version 0.2](results/beam_old.csv) and [version 0.3](results/beam_new.csv) produced the same lightest feasible masses to five decimal places. Average relative mass was 0.69008 with JANUS and 0.68339 with NSGA-II alone. Lower is better. JANUS won 7 pairs, tied 9 and lost 14. These results use the example's 5% replacement probability.

## Runtime

[Full studies, 0.2](results/wall_old.csv) · [Full studies, 0.3](results/wall_new.csv)

Median elapsed seconds over five seeds per shape, with 160 calls to a cheap linear residual objective. Includes in-memory Optuna, parameter suggestions, objective evaluation and CMA-ES updates. A slower simulator will change these ratios.

| Parameters | Residuals | 0.2 | 0.3 |
|---:|---:|---:|---:|
| 10 | 10 | 0.0355 | 0.0350 |
| 100 | 20 | 0.238 | 0.219 |
| 500 | 50 | 2.371 | 1.528 |

[Local model, 0.2](results/timing_old.csv) · [Local model, 0.3](results/timing_new.csv)

The separate microbenchmark measures one fit and four batches of eight guided draws, with a fixed window and a warm-up followed by eleven repeats. With 1,135 parameters, 111 residuals and a 300-point window the median decreased from 899.27 ms to 16.61 ms. This excludes the host, objective and trial storage. The new implementation caches the decomposition and uses a thin SVD for wide Jacobians. Dense-reference tests compare the step and covariance, allowing different Gaussian realizations.

## Reproduction

Windows x64, Python 3.12.16, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1. The scripts set one BLAS thread per process. Timings and trajectories can vary with numerical libraries and load.

Run the same scripts against two separate installations. From this directory, use the 0.2 environment first. The scripts print the imported package location so that you can verify it.

```shell
python compare_defaults.py old.csv --seeds 20 --start 1601 --workers 6
python geometry.py timing_old.csv
python wall_time.py wall_old.csv
```

Switch to the 0.3 environment.

```shell
python compare_defaults.py new.csv --seeds 20 --start 1601 --workers 6
python geometry.py timing_new.csv
python wall_time.py wall_new.csv
python summarize.py old.csv new.csv summary.csv
```

To check the bundled results directly, run `python summarize.py results/baseline_020.csv results/janus_030.csv summary.csv`.
