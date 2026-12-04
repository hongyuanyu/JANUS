# JANUS 中文导读

[English README](README.md) · [OptunaHub 单目标采样器](https://hub.optuna.org/samplers/janus/) · [OptunaHub 多目标采样器](https://hub.optuna.org/samplers/janus_moo/) · [论文](https://arxiv.org/abs/2608.22862)

**JANUS 是面向 AI for Science 的黑箱优化方法，已通过 OptunaHub 提供单目标和多目标两种采样器。** 拟合一条实验曲线时，两组参数可能有相近的总误差，一组偏离早期观测，另一组偏离晚期观测。把各观测点的误差保留下来，JANUS 就能从近期试验中估计参数变化对曲线各部分的影响，用这个局部雅可比矩阵指导下一批采样。整个过程无需离线训练，候选解占用原优化器已有的评估名额。

## 在 Optuna 中使用

| 实验目标 | 选择哪个采样器 | 如何使用实验结果 |
| --- | --- | --- |
| 找到使总误差最小的一组参数 | [`JanusSampler` · CMA-ES](https://hub.optuna.org/samplers/janus/) | 目标函数返回标量，并通过 `trial.set_user_attr("component_losses", ...)` 记录固定顺序的各项平方误差，供 JANUS 估计局部几何。 |
| 找到多个指标之间的折中解 | [`JanusMooCmixSampler` · NSGA-II](https://hub.optuna.org/samplers/janus_moo/) | 目标函数分别返回各项指标。JANUS 在 Pareto 前沿附近提出候选解，`study.best_trials` 给出当前互不支配的方案。 |

已有 Optuna 目标函数时，可从 OptunaHub 加载对应的包，再把采样器传给 `optuna.create_study`。两个条目标注的已验证 Optuna 版本均为 4.5.0。英文首页提供两个完整示例，分别演示如何由温度观测反推冷却时间常数，以及如何在悬臂梁的质量和挠度之间取舍。[冷却曲线拟合](README.md#fit-a-cooling-curve-with-cma-es) · [悬臂梁设计](README.md#explore-a-design-trade-off-with-nsga-ii)

## AI for Science 的应用场景

以下三项已发表研究使用了 Optuna。在同类工作流中，可以接入 JANUS，检验它能否在给定的评估预算内找到更好的参数。

- **材料科学**　有机材料带隙预测研究使用 Optuna 调优图注意力网络。尝试 JANUS 时，可以优化学习率和正则化强度，同时保留同一组验证材料各自的带隙预测误差。[材料带隙预测研究](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575)
- **天文学**　PICZL 使用 Optuna 调优从图像估计活动星系核红移的模型。类似任务可以记录各红移区间的验证误差，让高红移样本的拟合情况进入采样过程。[PICZL 论文](https://doi.org/10.1051/0004-6361/202452361)
- **热物理与建筑能耗**　已有研究使用 Optuna 标定建筑热平衡方程中的系数。类似的反问题可以把每个观测时刻的温度残差平方交给 JANUS，用整条曲线指导参数搜索。[建筑温度与制冷需求研究](https://doi.org/10.1016/j.jobe.2025.114392)

## JANUS 已验证的结果

在论文的同协议比较中，JANUS 在 30、100、500 维 BBOB 测试中分别与 CMA-ES 比较，随维度不同，在 16 个函数中的 11 至 15 个上取得改进。在 1,135 维无人机路径规划任务中，平均代价较最强基线降低 12.8%。在 38 个多目标任务上，JANUS 为 SMS-EMOA / AGE-MOEA2 带来 12 项改进，论文未报告显著退化。OptunaHub 提供的多目标实现以 NSGA-II 为基础。[实验结果与图表](README.md#benchmark-results) · [论文](https://arxiv.org/abs/2608.22862)
