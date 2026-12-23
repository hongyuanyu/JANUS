# 用带符号残差指导 JANUS 搜索

[English](residuals.md) · [返回首页](../README.zh-CN.md)

假设一个色块的红色通道目标值是 100。预测 98 和 102 的平方误差都是 4，残差分别是 −2 和 +2。保留这个差别，JANUS 就能从历史评估中估计每个参数对各项误差的影响，也就是残差的雅可比矩阵。计算总分时通常已经有了这些误差，无需再运行一次仿真。

## 自动选择搜索策略

`from janus_optuna import minimize` 适合有上下界的连续参数。函数输入为一维 NumPy 数组。返回标量时直接最小化，返回一维向量时自动最小化各分量的平方和。结果 `x` 是已评估的最佳点，`fun` 是对应的目标值，`nfev` 是实际调用次数。只要每次返回值有效，程序就会用完指定预算，最后不足一代的候选点也计入结果。

- **带符号残差**。单目标连续搜索默认从第一代完整样本开始，每代在历史参数变化张成的子空间内求解一次最小二乘问题。无需指定有效维数。单线程顺序评估时，局部候选点每刷新一次历史最好成绩，就可以用下一个种群位置继续修正，直到不再改善或用满半个种群。样本覆盖所有参数方向后，默认以受步长限制的第一个提议为中心，引导部分样本探索。显式设置 `cmix_candidate_center="mean"` 可沿用原来的分布均值中心。手动指定候选比例会关闭顺序修正。[数学推导](projected-model.zh-CN.md) · [实验](../benchmarks/feedback.zh-CN.md)
- **分项损失与手动设置**。非负分项损失先开平方，再拟合局部雅可比矩阵。指定数值型 `gn_lambda` 或修改默认的 `gn_ridge` 时使用常规的阻尼高斯牛顿模型。自动探索阻尼会随平均曲率和拟合误差调整。
- **更新频率**。其他模型预热后，完整的分项观测数超过参数个数，或连续标量观测数达到参数个数加二时，每代拟合一次。其余情况每四代尝试一次。
- **只有总分**。连续参数优先拟合带正则化的局部二次模型，只沿正曲率方向修正。离散参数或样本不足时退回线性拟合。数值退化时可以跳过提议，保留原生候选。
- **候选点分配**。默认设置 `cmix_candidate_frac="auto"` 下，标量模型每次至多提供一个局部候选点。拟合得到可用的参数空间度量时，另用约 40% 的种群沿拟合出的方向采样。可以显式指定 0 到 1 之间的比例。需要复现 0.3.0 的标量采样策略时，同时设置 `cmix_candidate_frac=0.4` 和 `fuse_every=4`。
- **停滞与重启**。默认的连续标量搜索中，若每代最优值和中间位置的得分长期都没有刷新纪录，JANUS 会先在历史最优解附近逐个试探参数。如果一直没有改善，会在本轮最后四分之一的完整试探批次中同时调整多个参数，分层覆盖各参数的取值范围。获得更好解时在新解附近精调，否则优先从联合试探中得分最好的点重启。所有评估计入原有预算。已提供残差、分项损失、离散参数或设置采样器 `n_jobs>1` 时，保持原策略。显式设置 `cmix_candidate_frac=0` 可沿用 0.3.1 的纯标量分配与单次搜索方式。[对照实验](../benchmarks/joint-search.zh-CN.md)
- **高级用法**。在 `JanusSampler` 中可以显式提供 `gn_lambda`、`cmix_lambda`、`gn_window` 和 `fuse_every`，或用 `pseudo_mode="linear"` 选择线性标量模型。默认值均无需手动设置。跨版本对比建议新建研究，同一随机种子的候选轨迹可能变化。

## Optuna

在本分支的仓库根目录运行 `python -m pip install ".[so]"` 即可使用单目标采样器。基于 NumPy 的 `cmaes` 负责种群更新。多目标采样器只需运行 `python -m pip install .`。两者都能使用带符号残差。

```python
r = (prediction - reference).ravel()
trial.set_user_attr("signed_residuals", r.tolist())
return float((r**2).mean())
```

每次都按相同的顺序和单位记录有限的一维向量。例如，色卡可按色块编号、再按 RGB 排列。原始残差带正负号，平方和或均方误差仍用于评价候选解。只有非负分项损失时可传 `component_losses`。不要把平方误差当成带符号残差。

本仓库的单目标和多目标采样器都接受 `signed_residuals`。多目标采样器优先使用整个拟合窗口中一致的带符号残差，其次使用完整的分项损失，默认最后才拟合标量模型。目标向量仍负责帕累托排序。

## Ray Tune 单目标调参

本分支无需安装 PyTorch 或 EvoTorch。更换 CMA-ES 后端后，即使随机种子相同，搜索轨迹也会变化。旧后端的检查点与新后端不兼容，切换时请新建研究。首页动图使用的是[此前的实现](https://github.com/hongyuanyu/JANUS/tree/1bd04f8c233b4291ab9a955abcdda2d1552b54e2)。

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

**合成色卡对照。** 同一版 `JanusSampler` 和 cmaes 0.13.1，同一组初始点，每组各 160 次评估，随机种子 0–9。最终最佳平方和的中位数从只传总分的 0.009501 降到带符号残差的 1.29 × 10⁻³¹。这个无噪声线性问题可以精确拟合，误差已接近浮点运算的精度极限。10 组中后者全部更低。[逐组数据](../assets/ray-signed-vs-scalar.csv)

这是顺序调用搜索器的结果。另用 Ray 2.61.0 的本机双 CPU 实例验证了 50 次试验，逐个检查了参数、总分和 72 项残差。适配器用到了 Ray 的内部试验映射，升级 Ray 后应重跑 `tests/test_ray_tune.py`。残差会进入试验日志和检查点，建议只保留必要的汇总误差。

## pymoo 双光源校准

```bash
python -m pip install ".[pymoo]"
python -m examples.pymoo_residuals --start-seed 10 --runs 20
python -m examples.pymoo_residuals --runs 30 --csv results.csv
```

[本地示例](../examples/pymoo_residuals.py)为冷、暖两种光照寻找一组共用的 RGB 增益和黑电平。一次评估同时返回两项均方误差 `F` 和 144 项 `signed_residuals`。SMS-EMOA 仍按两项目标筛选。前三代积累数据，接下来每代最多替换一个子代。每组共 12 代，每代 24 次评估。

第二条命令复现下表的 20 组结果。第三条命令还会运行 10 组探索实验，并把全部 30 组结果保存为 CSV。方向方案把一种光源的权重从 0 到 1 等间隔取 9 个值，另一种光源的权重取补数。拟合前，先将各组残差乘以对应权重的平方根。

![随机种子 10–29 的超体积配对变化。加权方向方案在 20 组中均高于基线。](../assets/pymoo-residuals.png)

| 方案 | 残差的作用 | 复核组中超体积超过基线的次数 | 超体积配对变化中位数 |
| --- | --- | ---: | ---: |
| `baseline` | 原始 SMS-EMOA | — | — |
| `metric` | 用雅可比矩阵调整采样方向和范围 | 12 / 20 | +0.04% |
| `direction` | 给两组残差分配不同权重，计算高斯–牛顿步 | 20 / 20 | +1.65% |

前 10 组用于探索。仅调整采样范围时，超体积有 3 组超过基线。加入方向计算后，又用种子 10–29 复核，表中只统计这 20 组。超体积参考点为 (0.02, 0.02)，越大越好。两个目标均值的最小值在方向方案中相对基线下降的中位数为 4.39%。[全部 30 组数据](../assets/pymoo-residuals.csv)

方向方案针对已知残差分组的最小二乘问题，属于实验性扩展。示例使用 pymoo 0.6.2 的公开 ask/tell 接口，尚未合入 pymoo。这两个合成算例的结果不能直接外推到真实设备或一般优化任务。
