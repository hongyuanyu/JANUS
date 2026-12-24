# JANUS benchmarks

[Home](../README.md) · [中文](README.zh-CN.md) · [Version history](../CHANGELOG.md)

## Search replays

These examples use JANUS 0.4.0 on a regularized least-squares problem. The two methods share the same initial samples and CMA-ES implementation. JANUS also uses the individual squared errors. The baseline disables candidate replacement. A run reaches the target when its best objective is within 0.001 of the analytical minimum.

| 10 dimensions, up to 400 evaluations | Runs reaching the target | Median evaluations to target |
| --- | ---: | ---: |
| JANUS | 21/21 | 41 |
| CMA-ES | 20/21 | 357 |

The [animation](../assets/janus.gif) shows coordinates 1 and 10 for seed 0, which took 41 and 346 evaluations respectively. The [paired results](../assets/janus-seeds.csv) cover seeds 0–20. A blank means the run missed the target and ranks after every successful run in the median.

[![Search paths projected from 100 dimensions, with objective gaps, parameter errors and candidate rankings.](../assets/search_3d.gif)](../examples/search_3d.py)

The 100-dimensional replay starts from the same 17 points. The paths show the best solutions projected onto three common principal components. All three panels on the right use the original 100 dimensions. The [model replay](../assets/how_janus_works.gif) follows generations 10–12 of this run.

Run these commands in the repository root. The recorded runs used Python 3.12, NumPy 2.5.5, Optuna 4.5.0 and cmaes 0.13.1 with one BLAS thread.

```bash
python -m pip install ".[examples]"
python -m examples.convergence
python -m examples.search_3d
python -m examples.how_janus_works
```

The 3D layout draws on Architect Labs’ [Redwood](https://architectlabs.com/blog/redwood) and [Frostbite](https://architectlabs.com/blog/frostbite) visualizations.

## Measured data

These archived measurements used JANUS 0.3.7. JANUS, DFO-LS and trust-region reflective least squares (TRF) received signed residuals. CMA-ES received the sum of squares. Numerical differences counted against the evaluation budget.

| Task | Budget | JANUS | CMA-ES | DFO-LS | Dense TRF |
| --- | --- | ---: | ---: | ---: | ---: |
| [Camera calibration](real_world/results/bal_summary.csv), held-out RMSE ↓ | 144 | 4.823 px | 10.084 px | 9.614 px | 10.084 px |
| [Drone localization](flight/results/summary.csv), mean flight RMSE ↓ | 630 per window | 0.593 m | 1.204 m | 0.578 m | 0.578 m |
| [NIST regression](real_world/results/nist_summary.csv), within 1% of certified loss ↑ | 100 × dimension | 67.8% | 42.8% | 97.2% | 97.2% |

The camera task fits 144 parameters for 16 cameras and scores 41,851 held-out observations. With a supplied sparsity pattern, TRF reached 4.632 px. The drone study uses 100 windows from 21 recorded flights. The NIST comparison covers two starting points for each of 18 models.

[Camera and NIST protocols](real_world/README.md) · [Flight protocol](flight/README.md) · [Flight timings](flight/results/timings.csv)

## Run the installed version

Install JANUS from the repository root first. The optional benchmark dependencies below cover the synthetic suites. Results go to a separate directory.

```bash
python -m pip install scipy coco-experiment
python benchmarks/bbob.py --output runs/bbob
python benchmarks/bbob.py cma --output runs/bbob
python benchmarks/coupled.py --output runs
python benchmarks/minpack.py --output runs/minpack.csv
python benchmarks/low_rank.py --output runs/low-rank
python benchmarks/nonzero.py runs/nonzero.csv
```

BBOB and the rotated landscapes use scalar scores. MINPACK compares scalar and residual feedback. The last two scripts test hidden low-dimensional structure and nonzero minimum loss. [Earlier reports, scripts and raw results](https://github.com/hongyuanyu/JANUS/tree/22baab09f2e61b27ac975c5b65b8e030d34eac80/benchmarks)
