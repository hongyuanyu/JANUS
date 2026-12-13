# Recursive self-improvement (RSI)

[Back to JANUS](../README.md) · [中文](rsi.zh-CN.md) · [AI for Science examples](ai-for-science.md)

**Research proposal.** Can JANUS get better at tuning its own search strategy? The current samplers adapt to observations within one study. Whether an updated sampler can tune its successor more effectively remains an open question.

## Proposed experiment

1. **Tune a second sampler.** Use one `JanusMooCmixSampler` to choose settings for another. Vary how often JANUS proposes a candidate (`cmix_prob`) and the scale of its sampling steps (`cmix_sigma`).
2. **Update the tuner.** Evaluate the settings on the ZDT multi-objective benchmarks. The [ZDT1-style example](../examples/multi_objective.py) illustrates one such task. Use the selected settings to configure the tuner for the next round.
3. **Test on a held-out task.** Reserve the [cantilever design problem](ai-for-science.md#beam-design-comparison) for this step. Give the original and updated tuners the same starting configuration, paired seeds and equal evaluation budgets.

## What would count as improvement?

For each tuner, measure how much tuning reduces the mass of the lightest beam that satisfies the deflection limit, relative to its starting configuration. Compare those reductions across paired runs. This tests whether the updated tuner is better at finding settings for a new task.

The existing beam comparison measures design quality under fixed sampler settings. The recursive tuning experiment is still a proposal. [Background on evaluating RSI](https://arxiv.org/abs/2610.27610)
