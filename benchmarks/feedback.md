# JANUS 0.3.7 results and evaluation budgets

[中文](feedback.zh-CN.md) · [Derivation](../docs/projected-model.md) · [Usage](../docs/residuals.md) · [Data](results/v037)

**We recommend 0.3.7 for continuous single-objective problems with signed residuals.** JANUS fits once per generation. Each strict improvement over the best score so far earns another correction within the population budget. Remaining slots retain exploration. Users do not need to set a rank, noise level or number of corrections. This comparison includes the changed reference weights, feedback and center of guided samples together.

## Evaluations to target

Arrows show 0.3.5 → 0.3.7. Paired runs share seeds and evaluation caps. Success uses the point returned at the end of the budget. The median counts calls until the incumbent first reaches the target, assigning infinity to misses. Noise can cause later incumbents to lose that status.

| Suite | Successes | Median first hit | Old only | New only |
|---|---:|---:|---:|---:|
| MINPACK, 840 cases | 649 → 765 | 566 → 351.5 | 11 | 127 |
| High-dimensional residuals, 960 | 871 → 909 | 43 → 33 | 11 | 49 |
| 3% noise on six families, 1,440 | 1,068 → 1,167 | 106 → 85 | 115 | 214 |
| Nonzero minimum, 240 | 128 → 130 | 323 → 210.5 | 3 | 5 |

[Bounded MINPACK](minpack.py) covers seven nonlinear systems in 8, 16 and 32 dimensions, ten repetitions per group of seeds. Each run stops at a sum of squares of 10⁻⁸ or 200 evaluations per dimension. Including full budgets on misses, total calls fell **31.1%**, from 1,135,779 to 782,565. Successes by seed group were 165 → 192, 164 → 189, 162 → 189 and 158 → 195.

Systems 13 and 14 improved from 10/120 and 58/120 to 60/120 and 118/120. They account for 110 of the 116 net additional successes. System 8 fell from 120/120 to 119/120. System 11 solved more cases but took more calls to reach the target at the median in three of four groups. For context, SciPy TRF, CMA-ES and scalar JANUS solved 531, 207 and 209 cases. Finite difference calls count against the budget. [First group](results/v037/minpack037.csv) · [Second group](results/v037/repeat037.csv) · [Additional seeds](results/v037/confirm)

## Noise, dimension and failure cases

[High-dimensional problems](low_rank.py) use 32, 100 and 300 parameters, 4 or 12 active directions and 300 evaluations per case. The threshold for relative squared error is 10⁻⁸ without noise and 10⁻⁴ with noise. The optimizer picks the incumbent by the observed score. Only the benchmark sees the underlying error. Noise levels refer to the initial RMS residual at the origin. Across eight families, the count meeting the target rose from 492 to 734 at 50 calls and from 747 to 871 at 100 calls.

With 3% noise added to all six underlying families, successes by seed group were 274 → 302, 268 → 296, 262 → 280 and 264 → 289. Across 480 cases per dimension, successes rose from 318 to 380 in 100D and from 359 to 413 in 300D. **In 32D the count dropped from 391 to 374** even though the median first hit was earlier in all four groups. [First group](results/v037/stress) · [Second group](results/v037/replicate) · [Additional seeds](results/v037/confirm)

[Nonzero minima](nonzero.py) mix a constant error orthogonally with the signal, giving a noiseless minimum of 0.25. We use 6, 12 and 24 dimensions with 80 evaluations per dimension. Thresholds on true excess loss are 10⁻⁴ for continuous jitter and 10⁻⁶ otherwise. Both versions solved all 60 saturation and all 60 chain problems. Jitter improved from 5/60 to 10/60. With a 5% chance of a large disturbance on each call, successes fell from 3/60 to 0/60 and median excess loss rose from 1.27 × 10⁻⁴ to 6.23 × 10⁻⁴. A single observation per point is unreliable under strong contamination. [Old](results/v037/nonzero035.csv) · [New](results/v037/nonzero037.csv) · [Additional seeds](results/v037/confirm)

## Regression checks and time

- The [Optuna comparison](results/v037/paired_summary.csv) covers 14 tasks and 20 seeds per task. Median calls on signed Rosenbrock fell from 216 to 88.5 and saturated color calibration from 51 to 23. This older harness counts first hits among all evaluated points. Under noise this differs from scoring the returned incumbent above. [Old](results/v035/paired035.csv) · [New](results/v037/paired037.csv)
- Scalar [BBOB](results/v037/bbob) covers 24 functions, four dimensions and ten instances with up to 1,000 calls per dimension. Both versions solved 433/960. Every recorded field matched apart from the version label.
- [Fixed-budget times](minimize_time.py) are single-threaded BLAS medians over seven seeds. For full-rank residuals, 500 calls in 5D took 14.6 → 18.8 ms and 4,000 calls in 40D took 292 → 286 ms. For low-rank residuals, 300 calls took 38.7 → 38.3 ms in 100D and 260 → 259 ms in 300D. [Old](results/v037/time035.csv) · [New](results/v037/time037.csv)
- [Fit timing](geometry.py) with 1,135 parameters, 300 independent observations and 111 residuals fell from 32.2 to 7.08 ms, median of 11 repeats after warmup. This case excludes guided draws, population updates and evaluations. The speedup applies to the fit alone. [Old](results/v037/fit035.csv) · [New](results/v037/fit037.csv)

The suites are synthetic. Replications change the seeds. Several tasks share structure. These experiments do not measure performance on production hardware or applications.

## Reproduction

Run `python benchmarks/check_feedback.py benchmarks/results/v037` to verify the stored cases, budgets, counts and scalar equivalence.

For new runs use two environments with the `so` extra, one per version, and the 0.3.7 scripts. We used Python 3.12.16, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1, SciPy 1.18.1 and COCO 2.8.4. Run the first block in each environment. Replace VERSION with 0.3.5 or 0.3.7 and TAG with 035 or 037 respectively. Run the second block once after collecting the results.

For the [additional seeds](results/v037/confirm), rerun only low_rank, nonzero and minpack under `run/confirm`. Use starts 20101, 21101 and 22101 for low_rank, add `--start 23101` for nonzero and use 91 and 101 for minpack. The checker includes that folder automatically if present. BBOB and Optuna regression runs are shared.

~~~bash
python benchmarks/low_rank.py VERSION --start 15101 --output run/holdout
python benchmarks/low_rank.py VERSION --stress --start 16101 --output run/stress
python benchmarks/low_rank.py VERSION --stress --start 17101 --output run/replicate
python benchmarks/nonzero.py run/nonzeroTAG.csv
python benchmarks/bbob.py VERSION --first-instance 121 --output run/bbob
python benchmarks/compare_defaults.py --start 1601 --seeds 20 run/pairedTAG.csv
python benchmarks/minimize_time.py run/timeTAG.csv
python benchmarks/geometry.py run/fitTAG.csv
python benchmarks/minpack.py --start 61 --output run/minpackTAG.csv
python benchmarks/minpack.py --start 81 --output run/repeatTAG.csv
~~~

~~~bash
python benchmarks/check_feedback.py run
python benchmarks/validate_bbob.py run/bbob --versions 0.3.5 0.3.7 --first-instance 121
python benchmarks/summarize.py run/paired035.csv run/paired037.csv run/paired_summary.csv
~~~
