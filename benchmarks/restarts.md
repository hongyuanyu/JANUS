# JANUS 0.3.2 adaptive restarts

[中文](restarts.zh-CN.md) · [README](../README.md) · [0.3.1 results](validation.md)

**JANUS solved 424 of 960 BBOB cases, up from 361 on the same instances.** At 1000D, 65 cases were solved only by 0.3.2 and two only by 0.3.1. Among 359 cases solved by both, 355 reached the target on the same evaluation. Most of the gain came from recovering stalled searches.

## How recovery works

1. Track the best and middle-ranked scores in each generation. A record in either keeps the current run active. One exceptionally good early point can take the rest of the population considerable time to approach.
2. After `20 + 2D` consecutive generations without either record improving, pause the local fit and CMA updates. Try changing one random coordinate of the incumbent per candidate. About half the proposals use a range of local scales and the rest sample the whole coordinate interval.
3. After roughly `30D` probe evaluations without further improvement, restart near the improved point if probes found a better solution, otherwise start from a random interior point. Discard the old model window and keep the global best.

All evaluations count against the original budget. This is automatic for default continuous scalar searches. Signed residuals, components, discrete variables and samplers configured for multiple workers retain their previous policy. [Settings and overrides](../docs/residuals.md)

## Paired results

The [COCO BBOB suite](https://coco-platform.org/testsuites/bbob/overview.html) supplied 24 functions, four dimensions and ten instances per combination. Development used instances 101–105. Validation used 111–120 of the same functions. We reran the controls on these instances, so counts differ from the previous release report.

D is the dimension. Each run stopped at a gap of at most 10⁻⁸ or the specified budget. Optimizers only saw scores. All four methods used the same bounds [−5, 5]ᴰ, initial center, population size, initial standard deviation of one sixth of the width and paired seeds. First-population hashes matched in every case. No runtime warnings were recorded.

The additional restart CMA-ES control uses the same stagnation test, random interior start distribution and fixed population size as JANUS. It restarts directly without probes. This is a custom control, distinct from IPOP and BIPOP.

| Budget | CMA-ES | Restart CMA-ES | JANUS 0.3.1 | JANUS 0.3.2 |
|---:|---:|---:|---:|---:|
| 20D | 1 | 1 | 46 | 46 |
| 50D | 3 | 3 | 48 | 48 |
| 100D | 8 | 8 | 70 | 68 |
| 200D | 57 | 59 | 82 | 101 |
| 500D | 200 | 214 | 258 | 290 |
| 1000D | 318 | 351 | 361 | **424** |

| At 1000D | Cases | CMA-ES | Restart CMA-ES | JANUS 0.3.1 | JANUS 0.3.2 |
|---|---:|---:|---:|---:|---:|
| 5D | 240 | 103 | 125 | 123 | 148 |
| 10D | 240 | 91 | 98 | 101 | 117 |
| 20D | 240 | 86 | 89 | 90 | 103 |
| 40D | 240 | 38 | 39 | 47 | 56 |
| f1–14 | 560 | 306 | 328 | 341 | 388 |
| Multimodal f15–24 | 400 | 12 | 23 | 20 | 36 |

- The largest gains over 0.3.1 came from f3 (0 → 21), f5 (21 → 40) and f21 (7 → 16). Across 51 log-spaced target gaps from 10² to 10⁻⁸, the four columns reached 46.98%, 50.58%, 51.38% and 59.43% coverage at 1000D.
- On f15–24, 11 of the 16 net additional hits came from 5D. The 40D count was only 3/100. No cases on f19, f20 or f24 reached the final target with 0.3.2.
- At 100D, two 40D f5 cases solved by the previous version were missed. At 1000D the two regressions were f23 in 5D on instance 111 and f11 in 20D on instance 116.
- Of the 332 cases solved by both restart CMA-ES and 0.3.2, JANUS reached the target earlier in 239 and later in 93. The tables include all runs.

[Breakdown](results/v032/bbob-summary.csv) · [CMA-ES](results/v032/cma.csv) · [Restart CMA-ES](results/v032/cma-restart.csv) · [0.3.1](results/v032/0.3.1.csv) · [0.3.2](results/v032/0.3.2.csv)

## Regression checks and wall time

Using the [previous bounded MINPACK protocol](validation.md), both releases solved 53/210 with scalar input and 113/210 with signed residuals at 200D. All residual rows matched. The 14 Optuna tasks with 20 paired seeds each retained identical best scores and first-hit counts, including 0/20 on each short-budget valley and multimodal task.

For a cheap 40D rotated quadratic with a fixed 100D budget, the median time over seven seeds after warm-up was 198.1 vs 198.3 ms for scores and 199.5 vs 199.5 ms for residuals. These are local timings.

[MINPACK](results/v032/minpack032.csv) · [Optuna summary](results/v032/paired_summary.csv) · [Optuna runs](results/v032/paired032.csv) · [Old timings](results/v032/time031.csv) · [New timings](results/v032/time032.csv)

## Reproduction

Use the scripts from 0.3.2, Python 3.12, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1, coco-experiment 2.8.4 and SciPy 1.18.1. Run in a fresh output directory with single-threaded BLAS. Start with the 0.3.1 wheel installed.

```shell
python /path/to/benchmarks/bbob.py 0.3.1 --first-instance 111
python /path/to/benchmarks/minimize_time.py time031.csv
python /path/to/benchmarks/compare_defaults.py paired031.csv --seeds 20 --start 1601
```

Switch to the 0.3.2 wheel in the same output directory.

```shell
python /path/to/benchmarks/bbob.py cma --first-instance 111
python /path/to/benchmarks/bbob.py cma-restart --first-instance 111
python /path/to/benchmarks/bbob.py 0.3.2 --first-instance 111
python /path/to/benchmarks/validate_bbob.py . --first-instance 111
python /path/to/benchmarks/minpack.py
python /path/to/benchmarks/minimize_time.py time032.csv
python /path/to/benchmarks/compare_defaults.py paired032.csv --seeds 20 --start 1601
python /path/to/benchmarks/summarize.py paired031.csv paired032.csv paired_summary.csv
```

To verify the included results from the repository root, run `python benchmarks/validate_bbob.py benchmarks/results/v032 --first-instance 111`. The checker verifies case identities, first populations, hit counts and evaluation budgets. BBOB output files resume by case, so keep independent replications in separate directories.
