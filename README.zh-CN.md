# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[English](README.md) · [论文](https://arxiv.org/abs/2608.22862) · [基准测试](benchmarks/README.zh-CN.md) · [版本记录](CHANGELOG.md)

**JANUS 是一种无导数优化算法。即使某次试验的结果更差，JANUS 也会利用它来判断下一步的搜索方向。** 它根据近期评估结果拟合局部模型，用模型生成的候选点替换种群中的部分样本，无需增加评估次数。

[![橙色的 JANUS 和青色的 CMA-ES 在同一个十维最小二乘问题上逼近最优解。](assets/janus.gif)](examples/convergence.py)

在这个十维最小二乘问题上，要让目标值与理论最小值相差不超过 0.001，**JANUS 需要 41 次评估，CMA-ES 需要 357 次**。这是 JANUS 0.4.0 与 CMA-ES 在 [21 组对照实验](assets/janus-seeds.csv)中的中位数。动图展示随机种子为 0 的一组。[复现实验](benchmarks/README.zh-CN.md#搜索过程)

## 快速上手

运行 `python -m pip install git+https://github.com/hongyuanyu/JANUS.git` 从 GitHub 安装。已有源码时，在仓库根目录运行 `python -m pip install .` 即可。

下面用三组读数和参考值校准传感器的增益与偏移量。目标函数返回每组读数校准后与参考值的差。

```python
import numpy as np
from janus_opt import minimize

def residuals(x):
    gain, offset = x
    readings = np.array([0.0, 1.0, 2.0])
    return gain * readings + offset - [1.0, 3.0, 5.0]

result = minimize(residuals, bounds=[(-5, 5)] * 2, max_evals=100, target=1e-10, seed=0)
print(result.x)  # [2. 1.]
```

`minimize` 可以直接最小化一个标量。返回残差向量时，它最小化各项残差的平方和。建议尽量保留正负号。例如，目标值为 100 时，98 和 102 的平方误差都是 4，但残差 −2 和 +2 表明两者需要朝相反方向调整。

[初始点、回调与批量评估](docs/minimize.zh-CN.md) · [如何使用残差](docs/residuals.zh-CN.md)

## JANUS 如何选择下一个候选点

有带符号的残差时，JANUS 会估计参数变化对各项误差的影响。即使样本数少于参数个数，它也能沿已经探索过的方向修正当前解。样本覆盖整个参数空间后，JANUS 还会用雅可比矩阵引导探索。只有一个总分时，JANUS 直接拟合分数随参数的变化。

[![JANUS 根据历史误差估计雅可比矩阵，生成候选点，再用新一轮的评估结果更新模型。](assets/how_janus_works.gif)](examples/how_janus_works.py)

[用三维轨迹观察 100 维搜索](assets/search_3d.gif) · [局部模型](docs/projected-model.zh-CN.md) · [残差投影的单步推导](docs/theory.zh-CN.md)

## 应用示例

| 任务 | 运行入口 |
| --- | --- |
| 批量拟合色彩校正矩阵 | [NumPy](examples/batch_calibration.py) · [Ray Tune](docs/residuals.zh-CN.md#ray-tune-单目标调参) |
| [从冷却曲线估计物理参数](docs/ai-for-science.zh-CN.md) | [Optuna 与 CMA-ES](examples/cooling.py) · [OptunaHub](https://hub.optuna.org/samplers/janus/) |
| 权衡悬臂梁的质量与挠度 | [Optuna 与 NSGA-II](examples/beam_design.py) · [Colab](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb) · [OptunaHub](https://hub.optuna.org/samplers/janus_moo/) |
| 在实测数据上比较算法 | [相机校准与曲线拟合](benchmarks/real_world/README.md) · [无人机定位](benchmarks/flight/README.md) |

[引用格式](README.md#citation) · [Apache 2.0 许可证](LICENSE) · [声明](NOTICE)
