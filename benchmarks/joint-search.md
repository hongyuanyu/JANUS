# JANUS 0.3.3 joint exploration

[中文](joint-search.zh-CN.md) · [README](../README.md) · [0.3.2 restarts](restarts.md)

**JANUS solved 433 of 960 BBOB cases, compared with 426 for 0.3.2 on the same instances.** At 1000D, 19 cases were solved only by 0.3.3 and 12 only by 0.3.2. The gain was small. An additional high-dimensional comparison was tied, so we treat this as an experimental candidate.

## Joint probes

When the best and middle-ranked scores both stall, JANUS first tries single-coordinate changes. If none improve the incumbent, it spends the last quarter of the scheduled full probe batches sampling all parameters jointly. A randomized Latin hypercube divides each parameter range into as many strata as there are candidates, samples each stratum once and permutes each column independently.

An improvement leads to local refinement. Otherwise the best finite joint sample, when available, seeds the next run. A less promising seed can lead to a different basin without replacing the best evaluated result. The existing evaluation budget and required inputs stay the same. [Settings and applicability](../docs/residuals.md)

## Paired scalar BBOB results

We used the [0.3.2 protocol](restarts.md). Development used subsets of instances 111–120. We reran all four methods on instances 121–130, 24 functions and four dimensions. The initial population hashes matched for every case. D is the parameter count. Success required a gap at most 10⁻⁸. The custom fixed-size CMA-ES restart control uses the same stagnation criterion and restarts directly at a random interior point.

| Budget | CMA-ES | Restart CMA-ES | JANUS 0.3.2 | JANUS 0.3.3 |
|---:|---:|---:|---:|---:|
| 100D | 6 | 7 | 70 | 70 |
| 200D | 57 | 60 | 97 | 97 |
| 500D | 220 | 234 | 278 | 287 |
| 1000D | 336 | 358 | 426 | 433 |

At 1000D, coverage of the 51 log-spaced targets rose from 59.09% to 59.71%. On f15–24 hits rose from 35 to 39 out of 400. On f21 hits rose from 15 to 22 out of 40, while f16 fell from 5 to 2. Across all functions the counts in 5D, 10D, 20D and 40D changed from 141, 123, 106 and 56 to 146, 124, 105 and 58 respectively.

[Breakdown](results/v033/bbob-summary.csv) · [CMA-ES](results/v033/cma.csv) · [Restart CMA-ES](results/v033/cma-restart.csv) · [0.3.2](results/v033/0.3.2.csv) · [0.3.3](results/v033/0.3.3.csv)

## High-dimensional replication

With the policy frozen, we ran f15–24 on instances 131–150 at 20 and 40 dimensions. At 1000D each version solved 21/400 with five unique hits per method. The 20D count fell from 12 to 10, while the 40D count rose from 9 to 11. Coverage went from 27.24% to 27.04%.

[Breakdown](results/v033/replicate/bbob-summary.csv) · [0.3.2](results/v033/replicate/0.3.2.csv) · [0.3.3](results/v033/replicate/0.3.3.csv)

## Separate 100D stress test

We also tested [three synthetic rotated landscapes](coupled.py) with known minimum zero. Each used ten paired seeds and up to 50,000 evaluations. These results are separate from BBOB. Lower median final error is better.

| Landscape | Restart CMA-ES | JANUS 0.3.2 | JANUS 0.3.3 |
|---|---:|---:|---:|
| Periodic | 2.2088 | 1.6268 | 1.5671 |
| Double well | 0.03502 | 0.03463 | 0.03463 |
| Twelve basins | 0.09091 | 0.04545 | ≤ 10⁻⁸ |

Of 30 pairs, 0.3.3 improved eight, matched 18 and worsened four. The last task had 4, 5 and 6 hits respectively. None reached 10⁻⁸ on the first two tasks. These small samples are exploratory.

[Restart CMA-ES](results/v033/coupled-cma-restart.csv) · [0.3.2](results/v033/coupled-0.3.2.csv) · [0.3.3](results/v033/coupled-0.3.3.csv)

## Startup time

The optimizer reuses scales within one search for parameters with equal spans and steps, keeping separate offsets. The initial identity covariance has a known eigensystem. Custom nonidentity matrices and later updates use the regular decomposition.

Median elapsed milliseconds for 11 seeds after warm-up, from the call to `minimize` through scoring the first population on a cheap sum of squares. Initial samples matched on all 88 pairs. These local measurements exclude imports and do not measure full-run speed.

| D | Shared 0.3.2 | Shared 0.3.3 | Distinct 0.3.2 | Distinct 0.3.3 |
|---:|---:|---:|---:|---:|
| 10 | 0.752 | 0.322 | 0.885 | 0.649 |
| 100 | 5.314 | 0.481 | 7.724 | 4.306 |
| 500 | 42.624 | 2.161 | 57.409 | 21.967 |
| 1000 | 191.135 | 8.586 | 218.890 | 47.443 |

[Old timings](results/v033/start032.csv) · [New timings](results/v033/start033.csv)

## Regression and reproduction

Both versions solved 53/210 scalar and 113/210 signed [bounded MINPACK cases](results/v033/minpack033.csv) with identical rows. Best scores and first hits matched on all 280 [Optuna pairs](results/v033/paired_summary.csv). [Individual results](results/v033/paired033.csv)

### Reproduction

Use Python 3.12, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1, coco-experiment 2.8.4 and SciPy 1.18.1. Run the 0.3.3 scripts in a fresh output directory. For each wheel, replace VERSION with its installed version (0.3.2 or 0.3.3) and use the same output directory for both versions.

```shell
python /path/to/benchmarks/bbob.py VERSION --first-instance 121
python /path/to/benchmarks/bbob.py VERSION --replicate --output replicate
python /path/to/benchmarks/coupled.py VERSION
python /path/to/benchmarks/startup.py start-VERSION.csv
python /path/to/benchmarks/compare_defaults.py paired-VERSION.csv --seeds 20 --start 1601
```

Then run the controls and validation.

```shell
python /path/to/benchmarks/bbob.py cma --first-instance 121
python /path/to/benchmarks/bbob.py cma-restart --first-instance 121
python /path/to/benchmarks/coupled.py cma-restart
python /path/to/benchmarks/validate_bbob.py . --first-instance 121
python /path/to/benchmarks/validate_bbob.py replicate --first-instance 131
python /path/to/benchmarks/minpack.py
python /path/to/benchmarks/summarize.py paired-0.3.2.csv paired-0.3.3.csv paired_summary.csv
```

For bundled data, use `benchmarks/results/v033` and its `replicate` subdirectory in the two validation commands. Use a new directory for independent runs because BBOB resumes by case ID.
