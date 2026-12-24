# 用带符号残差指导 JANUS 搜索

[English](residuals.md) · [返回首页](../README.zh-CN.md)

假设一个色块的红色通道目标值是 100。预测 98 和 102 的平方误差都是 4，残差分别是 −2 和 +2。保留这个差别，JANUS 就能从历史评估中估计每个参数对各项误差的影响，也就是残差的雅可比矩阵。计算总分时通常已经有了这些误差，无需再运行一次仿真。

## 根据目标函数选择反馈方式

| 可用信息 | `janus_opt.minimize` | Optuna 试验 |
| --- | --- | --- |
| 一个总分 | 直接返回要最小化的数值 | 返回总分 |
| 带符号的误差 | 返回残差向量，JANUS 最小化残差平方和 | 记录 `signed_residuals`，返回总分 |
| 非负的分项平方误差 | 各项开平方后再返回 | 记录 `component_losses`，返回总分 |

每次评估时，向量长度、分量顺序和单位应保持一致。例如，色卡可以按色块编号排列，每个色块依次记录 RGB 三个通道。已知误差正负时，尽量保留符号。直接把平方误差当作残差传入，会使误差再平方一次。

在连续参数搜索中，带符号的残差能让 JANUS 从第一代完整样本开始估计修正方向。按顺序评估时，如果修正点刷新了最优值，JANUS 还能在同一代内继续修正。只有总分时，样本足够后会拟合局部二次模型。

[直接优化](minimize.zh-CN.md) · [局部模型](projected-model.zh-CN.md) · [基准测试](../benchmarks/README.zh-CN.md)

## Optuna

在[冷却曲线示例](../examples/cooling.py)中，一次仿真就能得到每个测量时刻的预测温度。在目标函数内先记录温差，再返回均方误差。

```python
errors = predicted - observed
trial.set_user_attr("signed_residuals", errors.tolist())
return float((errors**2).mean())
```

[单目标优化](../examples/single_objective.py)使用 `optuna.create_study(sampler=JanusSampler(seed=0))`。[多目标优化](../examples/multi_objective.py)使用 `JanusMooCmixSampler`，并为每个目标指定优化方向。两种采样器都从 `janus_optuna` 导入。多目标优化中，帕累托排序仍由各目标值决定。

OptunaHub 的[单目标采样器](https://hub.optuna.org/samplers/janus/)和[多目标采样器](https://hub.optuna.org/samplers/janus_moo/)独立发布。通过 OptunaHub 加载时，请按对应页面的说明安装依赖。

## Ray Tune 单目标调参

```bash
python -m pip install ".[ray]"
python -m examples.ray_tune_residuals --compare --runs 10 --trials 160 --csv ray-results.csv
python -m examples.ray_tune_residuals --trials 160
```

第二条命令直接调用本地搜索器，第三条命令启动 Ray Tune。[色卡示例](../examples/ray_tune_residuals.py)用 24 个合成色块拟合 3×3 颜色校正矩阵，每次评估产生 72 个残差。在训练函数最后一次上报时同时传入总分和残差。

```python
from ray import tune
from janus_optuna.ray_tune import JanusSearch

search = JanusSearch(metric="loss", mode="min", seed=0)
# 在训练函数内
r = (prediction - reference).ravel()
tune.report({"loss": float(r @ r), "signed_residuals": r.tolist()})
```

将 `search` 传给 `tune.TuneConfig(search_alg=search, ...)`。示例用 `ConcurrencyLimiter` 按种群分批提交。搜索器按试验 ID 匹配反馈，在 Optuna 结束试验前写入残差。带总分的最终报告若缺少残差、含有非有限值或长度改变，搜索器会发出警告，在 Optuna 内将该次试验标记为失败。Ray 的结果列表仍可能保留这次试验。使用 `points_to_evaluate` 重新评估初始点。只提供标量分数时可使用 Ray 原生的 `OptunaSearch`。

残差会写入日志和检查点，请只上报拟合需要的误差。

## pymoo 双光源校准

```bash
python -m pip install ".[pymoo]"
python -m examples.pymoo_residuals --start-seed 10 --runs 20
```

[本地示例](../examples/pymoo_residuals.py)为冷、暖两种光照寻找一组共用的 RGB 增益和黑电平。一次评估同时返回两项均方误差 `F` 和 144 项 `signed_residuals`。SMS-EMOA 仍按两项目标筛选。前三代积累数据，接下来每代最多替换一个子代。每组共 12 代，每代 24 次评估。
