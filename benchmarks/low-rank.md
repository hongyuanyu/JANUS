# JANUS 0.3.4 · High-dimensional residual search

[中文](low-rank.zh-CN.md) · [Usage](../docs/residuals.md) · [Previous results](joint-search.md)

**With 300 evaluations per case, JANUS reached the target in 423 of 480 synthetic cases, up from 246.** Every case solved by 0.3.3 was also solved by 0.3.4. The median first hit fell from 253 to 64 evaluations, counting misses as infinity.

## An inverse step from observed changes

When only a few combinations of parameters affect the outputs, observations may already explain how the residuals change before they identify a full Jacobian.

For a continuous single objective with signed residuals, the automatic sampler can use the existing local proposal slot when the standard Gauss–Newton step is unavailable and the window contains at most as many observations as parameters. Let x and r be the means of the observed points and residuals, weighted by inverse squared residual norm. Stack the differences from these means as rows of ΔX and ΔR. Find the minimum-norm w minimizing ‖ΔRᵀw + r‖, then propose x + ΔXᵀw.

The numerical rank of ΔR must be positive, with at least twice as many observed differences (sample count minus one) as independent directions. The existing step limit and bounds apply. This requires no rank setting or extra calls. Scalar, unsigned component, discrete and multi-objective searches retain their previous policies. [Calculation](../janus_optuna/_geometry.py) · [Sampling](../janus_optuna/_engine.py)

## Paired results

| Parameters | 0.3.3 solved / 160 | 0.3.4 solved / 160 | Median first hit |
|---:|---:|---:|---:|
| 32 | 124 | 136 | 85 → 71 |
| 100 | 98 | 144 | 205 → 35 |
| 300 | 24 | 143 | >300 → 64 |

| Family, 60 cases each | 0.3.3 solved | 0.3.4 solved |
|---|---:|---:|
| Rotated linear | 27 | 60 |
| Redundant measurements | 41 | 60 |
| 1000-fold scale spread | 20 | 55 |
| Nonlinear coupling | 40 | 60 |
| Nonlinear output transform | 40 | 60 |
| Near-boundary target | 22 | 60 |
| 0.1% noise | 56 | 60 |
| 3% noise | 0 | 8 |

With strong noise the median final true relative error decreased from 7.18 × 10⁻⁴ to 2.54 × 10⁻⁴, but 52 cases missed the target. The other five failures had unequal scales. This suite tests synthetic residual structure. Real imaging and flight data remain untested.

## Protocol and trade-offs

- Each family uses 32, 100 and 300 parameters with 4 or 12 hidden directions. The boundary task targets 0.98 on the first few coordinates. The others use random orthogonal projections. Several families share underlying problems. Each combination uses seeds 8101–8110 held out from development. Both JANUS versions saw identical first populations, bounds of [−1, 1] and only signed residuals.
- True relative error is the sum of squares divided by its value at the origin. Targets are 10⁻⁸ without noise and 10⁻⁴ with noise. Independent Gaussian noise uses the stated fraction of the root mean square residual at the origin as its standard deviation. Select the incumbent on observed loss and score it on clean loss. A first hit can be lost under noise.
- After 100 calls, the two versions solved 105 and 318 cases. For context, SciPy TRF started at the origin with two-point finite differences and solved 115 cases within 300 calls. Counting every difference evaluation prevents TRF from completing even the first Jacobian at 300 dimensions. This comparison has limited relevance when derivatives are available.
- [Fixed-budget timing](minimize_time.py) on a cheap linear objective with four residuals, using all 300 calls and medians over seven seeds, rose from 28.9 to 32.1 ms at 100 dimensions and from 235.6 to 257.7 ms at 300 dimensions. The public `minimize` function uses the entire requested budget even after an early hit. [Old timings](results/v034/time033.csv) · [New timings](results/v034/time034.csv)
- In the [Optuna regression suite](results/v034/paired_summary.csv), the median first hit on the 30-parameter underdetermined problem fell from 71 to 29 calls with both versions solving 20/20. All 260 cases in the remaining 13 families matched. The 210 [MINPACK cases](results/v034/minpack034.csv) also matched the [prior results](results/v033/minpack033.csv), with 113 solved using signed residuals and 128 by TRF.

## Reproduction

The runs used Python 3.12.16, NumPy 2.5.5, Optuna 4.5.0, cmaes 0.13.1 and SciPy 1.18.1. Use this revision's scripts. Run the first two commands in separate environments with the matching JANUS version and the `so` extra. Use the newer environment with SciPy for the last two. Point both environments at the same output directory.

~~~bash
python benchmarks/low_rank.py 0.3.3 --output run
python benchmarks/low_rank.py 0.3.4 --output run
python benchmarks/low_rank.py trf --output run
python benchmarks/check_low_rank.py run
~~~

[Problems](low_rank.py) · [Checks](check_low_rank.py) · [0.3.3 data](results/v034/0.3.3.csv) · [0.3.4 data](results/v034/0.3.4.csv) · [TRF data](results/v034/trf.csv)
