# 用 JANUS 优化连续参数

[返回首页](../README.zh-CN.md) · [English](minimize.md) · [Optuna 接入](residuals.zh-CN.md)

在仓库根目录运行 `python -m pip install .`。如果已经下载 0.4.0 的 wheel，在文件所在目录运行 `python -m pip install janus_optuna-0.4.0-py3-none-any.whl`。安装包仍名为 `janus-optuna`。数组接口运行时只用 NumPy 和 cmaes，无需创建 Optuna 研究。

## 从已有参数出发

例如，要让两个参数的和接近 3、差接近 1，可以直接返回两项偏差。保留正负号，算法就能区分当前结果偏高还是偏低。

```python
from janus_opt import minimize

def errors(x):
    return [x[0] + x[1] - 3, x[0] - x[1] - 1]

history = []
result = minimize(errors, bounds=[(-5, 5)] * 2, x0=[0, 0], max_evals=100,
                  target=1e-10, callback=history.append, seed=0)
print(result.x, result.fun, result.nfev, result.stop_reason)
```

在这个例子中，解约为 `[2, 1]`。返回标量时 JANUS 直接最小化这个数。返回长度固定的一维向量时，目标为各项的平方和。若已有每项平方损失，可先开平方再返回，以免重复平方。只有一个标量得分时请直接返回它，尤其是可能为负的分数。

| 参数 | 含义 |
| --- | --- |
| `bounds` | 每个连续参数的有限上下界，按输入向量顺序排列 |
| `max_evals` | 允许评估的候选点总数，包含起点和最后不足一批的候选点 |
| `x0` | 可选的搜索中心，也是第一个评估点。省略时从区间中点附近采样 |
| `target` | 最佳目标值小于等于此值时停止。向量目标对应误差平方和 |
| `callback` | 每次评估后接收当前最佳结果。返回 `True` 主动停止，返回 `None` 或 `False` 继续 |
| `vectorized` | 设为 `True` 时按批评估，每批结束后才检查目标和执行回调 |
| `seed` | 固定随机种子以便复现 |

结果的 `x` 是已评估的最佳参数，`fun` 是相应的目标值，`nfev` 是已评估的点数。`stop_reason` 的取值依次为 `target`、`max_evals` 或 `callback`，同时满足多个条件时按此顺序判定。搜索过程中的回调快照可能尚无停止原因。默认不设置停止条件时会用完预算。

## 什么时候适合批量评估

若仿真器或 GPU 可以同时处理多组参数，可以一次传入形状为 `(n, d)` 的数组。每行是一组参数。返回 `(n,)` 表示每组一个标量，返回 `(n, m)` 表示每组有 m 个带符号误差。最后一批可能只有一行，也要保留批次维度。

```python
import numpy as np
from janus_opt import minimize

def errors(points):
    a, b = points.T
    return np.column_stack([a + b - 3, a - b - 1])

result = minimize(errors, bounds=[(-5, 5)] * 2, x0=[0, 0], max_evals=100,
                  target=1e-10, vectorized=True, seed=0)
print(result.x, result.nfev, result.stop_reason)
```

顺序评估可以用刚得到的新纪录继续修正同一代的下一个候选点。批量评估会先生成整批候选点，即使第一行已达标，也会统计所有已评估的点，保留整批中的最佳结果。上面的两种写法在本次验证中分别评估了 7 和 12 个点。批量模式只调用了两次目标函数。JANUS 将数组传给你的函数，实际的并行计算由函数自行安排。

[颜色校准示例](../examples/batch_calibration.py)从单位矩阵出发，同时计算 24 个合成色块的 72 个通道误差。在仓库根目录运行 `python examples/batch_calibration.py`。

## 从 0.3.7 升级

原来的 `from janus_optuna import minimize` 和 `.[so]` 安装方式继续有效。Optuna 采样器仍然接受旧的高级参数，新代码可把它们集中放进 `JanusOptions`。无需调整时只传种子即可。

```python
from janus_optuna import JanusOptions, JanusSampler

sampler = JanusSampler(seed=0)
custom = JanusSampler(seed=0, options=JanusOptions(fuse_every=2))
```

`JanusSampler(x0=...)` 接受参数名到初始值的映射，用于设置种群中心。若要指定 Optuna 的第一个试验，请使用 `study.enqueue_trial(...)`。多个独立目标需要用 [多目标采样器](../examples/multi_objective.py)。
