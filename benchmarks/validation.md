# JANUS 0.3.1 validation

[中文](validation.zh-CN.md) · [README](../README.md) · [Previous validation](README.md)

With one scalar score per evaluation and a budget of 1000D, JANUS 0.3.1 reached the final BBOB target in **359 of 960** runs. JANUS 0.3.0 solved 125 cases and CMA-ES solved 319. If the objective naturally produces signed errors, pass the vector directly. On the bounded MINPACK problems this raised the count from 53 to 113 of 210 with the same 0.3.1 defaults.

## What changed

- A scalar model contributes at most one local proposal per refit. A continuous search now attempts a quadratic fit each generation once enough observations are available. Extra metric samples take roughly 40% of a population only with a successful, consistent residual or component fit.
- A clipped or injected point can land far from a collapsed sampling distribution. Before the exponential step-size update, JANUS increases variance on affected axes to keep selected points within eight standard deviations per axis. Rejected points cannot trigger this adjustment. Evaluations and scores retain their original values.
- Batch sampling keeps the same random draws. A Cholesky check certifies full column rank in well-conditioned quadratic fits, with the original SVD check near degeneracy. No new required settings. [Settings guide](../docs/residuals.md)

## Scalar BBOB

The [COCO BBOB suite](https://coco-platform.org/testsuites/bbob/overview.html) supplied 24 functions, four dimensions and ten instances per function and dimension. Development used instances 91–100. Validation used 101–110 from the same function families. All functions used the same defaults.

Each run used a single start in [−5, 5]ᴰ, a centered mean, an initial standard deviation of one sixth of the width and clipping at the bounds. Seeds, population sizes and first-population hashes match across all three methods. Only scores were available to the optimizers. A run stopped on the COCO final target (gap at most 10⁻⁸) or the budget. D denotes dimension. The 51-target coverage column averages the proportion of log-spaced gaps reached from 10² to 10⁻⁸ over all 960 runs.

| Budget | CMA-ES solved | 0.3.0 solved | 0.3.1 solved | CMA-ES coverage | 0.3.0 coverage | 0.3.1 coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 20D | 2 | 43 | 43 | 7.16% | 11.33% | 11.85% |
| 50D | 3 | 45 | 44 | 11.65% | 15.45% | 16.48% |
| 100D | 11 | 65 | 67 | 17.70% | 20.79% | 22.35% |
| 200D | 56 | 77 | 73 | 24.54% | 24.24% | 27.95% |
| 500D | 206 | 106 | 246 | 39.28% | 28.49% | 43.85% |
| 1000D | 319 | 125 | **359** | 47.31% | 31.14% | **51.12%** |
| 1000D 预算 | 每组例数 | CMA-ES | 0.3.0 | 0.3.1 |

| At 1000D | Cases | CMA-ES | 0.3.0 | 0.3.1 |
|---|---:|---:|---:|---:|
| 5D | 240 | 108 | 44 | 118 |
| 10D | 240 | 94 | 31 | 101 |
| 20D | 240 | 79 | 24 | 90 |
| 40D | 240 | 38 | 26 | 50 |
| f1–5 | 200 | 73 | 67 | 87 |
| f6–9 | 160 | 96 | 44 | 100 |
| f10–14 | 200 | 133 | 0 | 149 |
| f15–19 | 200 | 3 | 5 | 5 |
| f20–24 | 200 | 14 | 9 | 18 |

At 1000D, 52 cases were solved only by 0.3.1 and 12 only by CMA-ES in their paired comparison. The early lead at 100D includes 40 sphere cases. Excluding those, 0.3.1 and CMA-ES solved 27 and 11 cases. The largest recovery over 0.3.0 was on f10–14. Difficult multimodal problems remain a limitation with 23/400 hits on f15–24. Relative to 0.3.0, hits fell from 27 to 17 on f5 and from 8 to 2 on f7. The older release solved slightly more cases at 50D and 200D.

The 0.3.0 run logged 231 overflow warnings across 22 cases. Neither 0.3.1 nor CMA-ES logged any. All cases are included in the [breakdown by function, dimension and budget](results/v031/bbob-summary.csv). Raw data are available for [CMA-ES](results/v031/cma.csv), [0.3.0](results/v031/0.3.0.csv) and [0.3.1](results/v031/0.3.1.csv).

## Bounded MINPACK and regression checks

We adapted systems 8–14 from [MINPACK file15](https://netlib.org/minpack/ex/file15) to [−2, 2]ᴰ, using dimensions 8, 16 and 32 with ten seeds each. Success required a sum of squares at most 10⁻⁸ within 200D calls. SciPy TRF started at the first population member with the usual interior shift on active bounds. Its two-point finite differences count toward the same call budget.

| Input | Method | Solved out of 210 |
|---|---|---:|
| Score | CMA-ES | 47 |
| Score | JANUS 0.3.0 → 0.3.1 | 39 → 53 |
| Residuals | JANUS 0.3.0 → 0.3.1 | 113 → 113 |
| Residuals | SciPy TRF | 128 |

Residual success status matched on all cases, with some changes in first-hit times. Scalar JANUS gained 21 and lost 7 cases. System 11 fell from 8/30 to 4/30. [Previous runs](results/v031/minpack030.csv) · [New runs](results/v031/minpack031.csv)

The [14 Optuna tasks](results/v031/paired_summary.csv) reused 20 paired seeds each. Final best errors matched exactly on 200 residual and component runs. Among 80 scalar runs the best loss improved in 59 and worsened in 21. Neither version reached the target on the valley or multimodal tasks. [Individual runs](results/v031/paired031.csv)

## Wall time

Median elapsed milliseconds over seven seeds after warm-up, using `minimize` on the same cheap rotated quadratic for exactly 100D calls. Residual runs took about 10–13% less time. More frequent scalar fits cost about 13–17% more time. Wall time depends on objective cost and hardware. [Old timings](results/v031/time030.csv) · [New timings](results/v031/time031.csv)

| D | Scalar 0.3.0 | Scalar 0.3.1 | Residual 0.3.0 | Residual 0.3.1 |
|---:|---:|---:|---:|---:|
| 5 | 18.3 | 21.5 | 21.8 | 19.7 |
| 20 | 69.5 | 78.3 | 83.5 | 72.6 |
| 40 | 173.1 | 197.3 | 224.0 | 200.9 |

## Reproduction

These are local experiments on synthetic problems. We used Python 3.12, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1, coco-experiment 2.8.4 and SciPy 1.18.1. The two benchmark-only dependencies are coco-experiment for BBOB and SciPy for MINPACK. Use single-threaded BLAS. Run the scripts in a clean output directory with the respective wheel installed. Keep the scripts together and replace the path below with their location.

With 0.3.0 installed, use the 0.3.1 benchmark scripts for both versions.

```shell
python /path/to/benchmarks/bbob.py 0.3.0
python /path/to/benchmarks/minpack.py
python /path/to/benchmarks/minimize_time.py time030.csv
python /path/to/benchmarks/compare_defaults.py paired030.csv --seeds 20 --start 1601
```

Save `minpack.csv` as `minpack030.csv` before switching to 0.3.1. BBOB resumes existing files by case ID, so use a fresh directory for each replication.

```shell
python /path/to/benchmarks/bbob.py cma
python /path/to/benchmarks/bbob.py 0.3.1
python /path/to/benchmarks/validate_bbob.py .
python /path/to/benchmarks/minpack.py
python /path/to/benchmarks/minimize_time.py time031.csv
python /path/to/benchmarks/compare_defaults.py paired031.csv --seeds 20 --start 1601
python /path/to/benchmarks/summarize.py paired030.csv paired031.csv paired_summary.csv
```

To check the included data from the repository root, run `python benchmarks/validate_bbob.py benchmarks/results/v031` and `python benchmarks/summarize.py benchmarks/results/janus_030.csv benchmarks/results/v031/paired031.csv paired_summary.csv`. The BBOB check rejects duplicate or missing cases, inconsistent hit counts and mismatched first populations.
