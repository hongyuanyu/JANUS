# Cooling curves and cantilever design

[Back to JANUS](../README.md) · [中文](ai-for-science.zh-CN.md)

Fit a cooling curve from five temperature readings or search for a lighter beam under a deflection limit. Run the commands from the root of the repository or the unpacked source release.

## Estimate physical parameters

Two cooling curves can have the same mean squared error even when one predicts temperatures that are too high and the other predicts temperatures that are too low. The [cooling example](../examples/cooling.py) saves predicted minus observed temperatures in `signed_residuals`. JANUS uses those errors to estimate how ambient temperature and the cooling time constant affect the fit.

```bash
python -m pip install .
python examples/cooling.py
```

The script prints the estimated ambient temperature, cooling time constant and root mean squared error.

## Design a lighter cantilever

How much mass can we remove without increasing tip deflection? The [beam example](../examples/beam_design.py) varies the width and height of a rectangular section while keeping the material, length and load fixed.

[![JANUS searches 300 beam designs. Teal points trace the current Pareto front and orange marks the lightest design under the deflection limit.](../assets/beam_design.gif)](../examples/beam_design.ipynb)

After 300 evaluations with seed 0, the selected beam had **28.8% less mass** and **22.7% less tip deflection** than the original design. Teal points mark the Pareto front. The orange point marks the lightest design that meets the deflection limit.

```bash
python -m pip install .
python examples/beam_design.py
```

For relative width $w$ and height $h$ in $[0.5, 2]$, relative mass is $wh$ and relative tip deflection is $1/(wh^3)$. With deflection capped at its original value, the minimum relative mass is $2^{-2/3}$. The theoretical maximum mass reduction in this model is **37.0%**.

Change the limit in the [notebook](../examples/beam_design.ipynb) to select another design from the same run. Open it locally in Jupyter with Matplotlib installed or [run it in Colab](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb). The setup cell uses the current GitHub source when no local copy is present.

### Beam design comparison

```bash
python examples/beam_design.py --compare 10 --trials 300
```

The [comparison script](../examples/beam_design.py) runs NSGA-II with and without JANUS on seeds 0–9. Both use the same objectives, bounds, population size (32) and evaluation budget. JANUS uses `cmix_prob=0.05` after 100 warm-up trials. For each run, the script reports the lowest relative mass among designs with relative deflection ≤ 1. The means include only pairs where both samplers found a feasible design.

| Sampler | Mean relative mass | Feasible runs |
| --- | ---: | ---: |
| NSGA-II | 0.69203 | 10/10 |
| JANUS | 0.68935 | 10/10 |

The means were close. Compared with NSGA-II alone, JANUS found a lighter beam in **3** pairs, tied in **3** and found a heavier beam in **4**. The 28.8% reduction shown above is relative to the original beam. These runs used Python 3.12, Optuna 4.5.0 and NumPy 2.5.5.
