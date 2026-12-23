# JANUS 0.3.5 · Evaluating the unified local model

[中文](projection.zh-CN.md) · [Derivation](../docs/projected-model.md) · [Previous results](low-rank.md)

One projected least-squares fit now proposes points for continuous single-objective problems with signed residuals. This removes the previous sample-to-residual-rank gate and the scheduled switch between inverse and forward proposals. The fit, timing and guided samples change together. These results compare the complete versions.

## MINPACK

The [seven bounded systems](minpack.py) use 8, 16 and 32 parameters with ten runs per dimension. The budget is 200 calls per parameter and the target is a sum of squares at most 10⁻⁸. The arrows show 0.3.4 → 0.3.5. Replication changes the random initialization seeds, keeping the same functions.

| Function | Original runs 1–10 | Replication 31–40 |
|---|---:|---:|
| 8 | 28 → 30 | 30 → 30 |
| 9 | 30 → 30 | 30 → 30 |
| 10 | 30 → 30 | 30 → 30 |
| 11 | 19 → 24 | 15 → 26 |
| 12 | 0 → 30 | 0 → 30 |
| 13 | 1 → 0 | 0 → 3 |
| 14 | 5 → 15 | 10 → 12 |
| **Σ** | **113 → 159** | **115 → 161** |

On replication, 51 cases were solved only by the new version and five only by the old one, all five on function 14. Function 12 accounts for 30 of the 46 net additional successes. Excluding it, the count increased from 115/180 to 131/180. Function 13 remains difficult at 3/30. SciPy TRF solved 142 cases and CMA-ES solved 49. TRF started at the first population member with all finite differences counted.

[Original baseline](results/v034/minpack034.csv) · [Original new](results/v035/minpack035.csv) · [Replication baseline](results/v035/holdout/minpack034.csv) · [Replication new](results/v035/holdout/minpack035.csv)

## High-dimensional synthetic residuals

The [eight families and scoring protocol](low-rank.md) use 300 calls per case and a relative squared error target of 10⁻⁸, relaxed to 10⁻⁴ with noise. The best observed point is scored on its clean error. A first hit can be lost. Misses count as infinity for median first hits.

With the original seeds 8101–8110, the versions solved 423 and 434 cases. The table uses a separate set of seeds 9101–9110 run after freezing the implementation. The two versions started with identical populations for every case.

| Parameters | Solved at budget | Median first hit |
|---|---:|---:|
| 32 | 135 → 153 | 71 → 29 |
| 100 | 144 → 143 | 52 → 52 |
| 300 | 143 → 142 | 53.5 → 64 |
| **Σ** | **422 → 438** | **60.5 → 43** |

In replication, 20 cases were solved only by the new version and four only by the old one. The net gain came from 32 dimensions. After 100 calls, the number solved increased from 313 to 361 across dimensions, but the 300-dimensional median first hit worsened. At 3% noise the count improved from 7/60 to 20/60, leaving 40 misses. Families share some underlying problems. Results on real devices remain unverified.

[Original baseline](results/v034/0.3.4.csv) · [Original new](results/v035/0.3.5.csv) · [Replication baseline](results/v035/holdout/0.3.4.csv) · [Replication new](results/v035/holdout/0.3.5.csv)

## Regression and overhead

- [Optuna](results/v035/paired_summary.csv) used 20 seeds per family. The median first hit fell from 51 to 11 calls on the synthetic color chart and from 496 to 216 on Rosenbrock. Scalar and unsigned component results matched. [Individual runs](results/v035/paired035.csv)
- [Fixed-budget timing](minimize_time.py) used cheap objectives, single-threaded BLAS and medians over seven seeds. At 40 dimensions a full-rank linear residual took 197 → 295 ms for 4,000 calls. With four residuals at 100 and 300 dimensions, 300 calls took 31.3 → 37.4 ms and 241 → 254 ms respectively. The extra decompositions cost time. An earlier hit does not stop `minimize` from using its full budget. [Old timings](results/v035/time034.csv) · [New timings](results/v035/time035.csv)

## Replication

Use Python 3.12.16, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1 and SciPy 1.18.1. Use this revision's scripts in two environments with the matching JANUS installation and its `so` extra. Run the first two commands with their respective versions and a shared output path. Run the final command in both environments and save each working directory's `minpack.csv` separately.

~~~bash
python benchmarks/low_rank.py 0.3.4 --start 9101 --output run
python benchmarks/low_rank.py 0.3.5 --start 9101 --output run
python benchmarks/check_low_rank.py run --start 9101 --versions 0.3.4 0.3.5
python benchmarks/minpack.py --start 31
~~~
