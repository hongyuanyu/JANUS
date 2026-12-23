# JANUS 0.3.0 default settings

[0.3.7 feedback and exploration](feedback.md) · [0.3.5 unified local model](projection.md) · [0.3.4 residual search](low-rank.md) · [0.3.3 joint exploration](joint-search.md) · [0.3.2 adaptive restarts](restarts.md) · [See the 0.3.1 BBOB, MINPACK and regression results.](validation.md)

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
