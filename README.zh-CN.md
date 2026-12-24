# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[![在 Colab 中运行悬臂梁设计示例](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb)
[![OptunaHub 单目标](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub 多目标](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[English](README.md) · [论文](https://arxiv.org/abs/2608.22862)

**JANUS 根据已有的评估结果决定下一步搜索的方向。** 它估计各项误差如何随参数变化，在原有评估预算内为 CMA-ES 或 NSGA-II 生成候选解，无需离线训练或计算目标函数的梯度。两款采样器均已由 OptunaHub 收录。

[快速上手](#快速上手) · [三维搜索](#在三维空间中观察-100-维搜索轨迹) · [算法原理](#janus-如何生成候选解) · [实验结果](#实验结果) · [AI for Science](docs/ai-for-science.zh-CN.md) · [RSI 研究设想](docs/rsi.zh-CN.md) · [引用](README.md#citation)

[![橙色为 JANUS，青色为 CMA-ES。两种方法在同一参数空间中搜索，分别在第 81 次和第 357 次评估时达到目标精度。](assets/janus.gif)](examples/convergence.py)

**达到相同精度，JANUS 用了 81 次评估，CMA-ES 用了 357 次。** 这个 10 维正则化最小二乘算例用全部 10 个参数计算目标函数值，与理论最优值相差不超过 0.001 即为达标。动图展示第 1 和第 10 个参数的变化（随机种子为 0）。[查看 21 组对照实验](#单目标收敛对比)

## 快速上手

安装 `python -m pip install ".[so]"` 后，可以直接把函数、参数范围和评估预算交给 JANUS。

```python
from janus_optuna import minimize

result = minimize(lambda x: [x[0] + x[1] - 3, x[0] - x[1] - 1],
                  bounds=[(-5, 5), (-5, 5)], max_evals=100, seed=0)
print(result.x, result.fun, result.nfev)
```

返回一个数时，JANUS 直接最小化这个数。返回一维误差向量时，JANUS 保留误差方向并最小化平方和。上例的解为 `[2, 1]`。默认自动选择局部模型、阻尼和更新频率。[使用说明](docs/residuals.zh-CN.md) · [统一局部模型](docs/projected-model.zh-CN.md) · [0.3.7 版实验与复现](benchmarks/feedback.zh-CN.md)

首页动图记录的是[早期版本](https://github.com/hongyuanyu/JANUS/tree/1bd04f8c233b4291ab9a955abcdda2d1552b54e2)的搜索过程。当前版本的轨迹和达标次数会有所不同。

在仓库根目录或解压后的源码目录中，按优化目标选择安装命令。

| 优化目标 | 安装命令 | 采样器 | 示例 |
| --- | --- | --- | --- |
| 多目标 | `python -m pip install .` | `JanusMooCmixSampler` | [悬臂梁设计](examples/beam_design.py) · [ZDT1](examples/multi_objective.py) |
| 单目标 | `python -m pip install ".[so]"` | `JanusSampler` | [冷却曲线拟合](examples/cooling.py) · [平移球函数](examples/single_objective.py) |

多目标示例只需 Optuna 和 NumPy，运行 `python examples/beam_design.py` 即可。单目标示例使用基于 NumPy 的 cmaes，安装单目标依赖后运行 `python examples/cooling.py`。[查看两个示例的原理和结果](docs/ai-for-science.zh-CN.md)

<details>
<summary>接入自己的 Optuna 目标函数</summary>

已有 Optuna 目标函数时，可直接在 `optuna.create_study` 中指定采样器。下面的单目标示例用三个观测点拟合一条直线。

```python
import numpy as np
import optuna
from janus_optuna import JanusSampler

def objective(trial):
    slope = trial.suggest_float("slope", -5.0, 5.0)
    offset = trial.suggest_float("offset", -2.0, 2.0)
    prediction = slope * np.array([0.0, 1.0, 2.0]) + offset
    errors = prediction - np.array([1.0, 2.9, 5.1])
    trial.set_user_attr("signed_residuals", errors.tolist())
    return float((errors**2).mean())

study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=200)
print(study.best_params, study.best_value)
```

- **误差分量**优先用 `signed_residuals` 保留正负号。只有非负分项损失时使用 `component_losses`。每次评估保持分量的数量和顺序一致。只有总分时直接返回标量。
- **搜索空间**中，单目标优化需要至少一个可变的数值参数，多目标引导采样需要至少两个，在每次试验中使用相同的名称和取值范围。单目标采样器对其余参数独立采样。多目标优化时，如果各次试验共有的参数中包含类别变量，则由 NSGA-II 生成候选解。

多目标优化时，让目标函数返回元组，在 `directions` 中依次指定每个指标的优化方向。下例同时最小化误差、最大化得分。

```python
import optuna
from janus_optuna import JanusMooCmixSampler

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    error = x**2 + y**2
    score = x + y
    return error, score

sampler = JanusMooCmixSampler(population_size=32, seed=0)
study = optuna.create_study(directions=["minimize", "maximize"], sampler=sampler)
study.optimize(objective, n_trials=300)
print(len(study.best_trials))
```

</details>

<details>
<summary>安装 Wheel 或通过 OptunaHub 加载采样器</summary>

在包含安装包的目录运行 `python -m pip install "janus_optuna-0.3.7-py3-none-any.whl[so]"`。OptunaHub 的[单目标采样器](https://hub.optuna.org/samplers/janus/)和[多目标采样器](https://hub.optuna.org/samplers/janus_moo/)独立发布。

```bash
python -m pip install optunahub optuna numpy
```

```python
import optunahub

moo = optunahub.load_module(package="samplers/janus_moo")
sampler = moo.JanusMooCmixSampler(seed=0)
```

如果要加载单目标采样器，请先安装 `torch` 和 `evotorch`，再调用 `optunahub.load_module(package="samplers/janus").JanusSampler` 获取采样器类。

</details>

## 在三维空间中观察 100 维搜索轨迹

两种方法从相同的 17 个样本出发。将目标函数值与理论最优值之差降到 0.001 以内，JANUS 用了 **341 次评估**，CMA-ES 用了 **2,523 次**（随机种子为 0）。蓝线表示重合的轨迹，橙线代表 JANUS，青线代表 CMA-ES。

[![左侧是三维搜索轨迹，右侧依次显示目标函数值与最优值的差距、最优解中各参数的精度，以及当代 17 个候选解的达标情况。](assets/search_3d.gif)](examples/search_3d.py)

第 21 代结束时，JANUS 找到的最优解中有 **91 个参数**的绝对误差不超过 0.01，CMA-ES 有 **4 个**。这一代，JANUS 只有 1 个候选解达标。到第 106 代，**17 个候选解首次全部达标**。

<details>
<summary>图例、投影原理与复现方法</summary>

左侧的轨迹由每代结束时的历史最优解连成。[脚本](examples/search_3d.py)对参数误差加权，使其平方和等于目标函数值与最优值之差。两种方法共评估 5,100 个样本，合并后做一次主成分分析（PCA）。前三个主成分解释了总方差的 42.9%。画面旋转时，投影坐标系保持不变。

浅蓝色球体是目标区域的投影。右侧三幅图都基于完整的 100 维数据。

- **上图**的虚线表示目标精度。轨迹进入球内时，实际误差仍可能超过目标。
- **中图**的每格对应当前最优解中的一个参数。绝对误差不超过 0.01 时，方格就会亮起。这个阈值相当于参数取值范围的 1%。找到更好的解时，亮起的方格也可能变少。
- **下图**将每种方法的 17 个候选解从好到差排列，实心点表示达标。虚线以下使用线性刻度，以上使用对数刻度。理论最优解只用于事后分析。

```bash
python -m pip install ".[examples]"
python -m examples.search_3d
```

图表布局参考了 Architect Labs 的 [Redwood](https://architectlabs.com/blog/redwood) 和 [Frostbite](https://architectlabs.com/blog/frostbite)。

</details>

## JANUS 如何生成候选解

下面逐次回放 100 维搜索中的评估过程。JANUS 在**第 13、17、21 代**重新估计局部雅可比矩阵，生成 1 个精修点（橙色）和 7 个探索点（蓝色）。其余 9 个候选解由 CMA-ES 生成（青色）。

[![从历史残差估计雅可比矩阵，用它生成精修点和探索点，再将评估结果写回历史记录。](assets/how_janus_works.gif)](examples/how_janus_works.py)

<details>
<summary>如何读懂热图和复现动图</summary>

两次更新之间，JANUS 沿用上一次估计的曲率信息生成 7 个探索点，CMA-ES 生成 10 个候选解。每代始终只评估 17 个候选解。右侧的深色阶梯线记录迄今找到的最优结果，橙色方块对应第 205、273 和 341 次评估。

每次重新拟合雅可比矩阵和完成随后的首次评估时，动图都会短暂停留。左侧的残差热图按代排列，每格显示该代所有候选解在 10 个残差分量上的平均值。雅可比矩阵热图的每格显示一个 10 × 10 区块的均值，计算时保留正负号。求解器仍使用完整矩阵。

用 `python -m pip install ".[examples]"` 安装示例依赖后，运行 `python -m examples.how_janus_works` 即可生成动图。[回放脚本](examples/how_janus_works.py) · [静态原理图与公式](assets/method.png) · [参数说明](README.md#how-janus-works)

</details>

## 实验结果

### 0.3.7 改进了什么

JANUS 每代只拟合一次局部模型。当修正后的候选解刷新历史最优值时，算法会利用带符号误差的变化继续修正下一步。修正和探索共用原有种群的评估预算。[数学推导](docs/theory.zh-CN.md) · [新旧版本对照](benchmarks/feedback.zh-CN.md)

| 任务 | 评估预算 | JANUS 0.3.7 | 对照结果 |
| --- | --- | ---: | --- |
| [MINPACK](benchmarks/feedback.zh-CN.md) 达标数 | 最多为维度的 200 倍 | **765/840** | 0.3.5 为 649/840，新版总评估次数减少 **31.1%** |
| [相机校准](benchmarks/real_world/README.md)，144 个参数 | 144 次 | **4.823 像素** | CMA-ES 10.084，DFO-LS 9.614，稀疏 TRF 4.632 |
| [无人机定位](benchmarks/flight/README.md)，63 个参数 | 每个窗口 630 次 | **0.593 米** | CMA-ES 1.204，DFO-LS 0.578，TRF 0.578 |

后两项分别统计留出观测的重投影均方根误差和 21 次离线飞行的平均三维定位均方根误差。JANUS 读取带符号误差，CMA-ES 只读取误差平方和。仅提供标量的 BBOB 测试中，新旧版本均解出 433/960 例。[实验条件与适用范围](benchmarks/README.zh-CN.md)

### 单目标收敛对比

在 10 维算例的 21 组实验中，JANUS 首次达标所需评估次数的中位数比 CMA-ES 低 **76%**。[另见悬臂梁设计对照实验](docs/ai-for-science.zh-CN.md#悬臂梁设计对比)

| 方法 | 达到目标精度的组数 | 首次达标所需评估次数的中位数 |
| --- | ---: | ---: |
| JANUS | 21/21 | 81 |
| CMA-ES | 20/21 | 338 |

<details>
<summary>复现 21 组对照实验</summary>

```bash
python -m pip install ".[examples]"
python -m examples.convergence
```

[脚本](examples/convergence.py)用 21 个随机种子（0 到 20）重复实验。每组中，两种方法使用相同的初始样本、参数范围和 CMA-ES 实现，各评估 400 次。基线关闭了 JANUS 的候选解替换功能。以下结果来自 CPU 环境，使用 Optuna 4.5.0、PyTorch 2.15.0 和 EvoTorch 0.6.1。

计算中位数时，CMA-ES 未达标的那一组按超过 400 次处理。实际运行时间还取决于每次评估和生成候选解的耗时。

</details>

### 当一个变量只能取整数

在 [SphereInt](https://github.com/EvoConJP/CMA-ES_with_Margin#demonstration) 上，两种方法的前 48 个采样点完全相同。动图展示的是随机种子为 1 的一次实验。CMA-ES 的整数变量最终停在了 1，JANUS 在第 10 代首次采到了 0。

[![左侧为 CMA-ES，右侧为 JANUS。空心圆表示取整前的样本，实心圆表示实际评估的点。](assets/sphere-int.gif)](assets/sphere-int.gif)

每次运行评估 180 个候选点，以损失值不超过 10⁻⁴ 为达标条件。**20 组配对实验中，JANUS 达标 16 组，CMA-ES 达标 12 组。** 这里使用[连续变量版 JANUS](https://github.com/CyberAgentAILab/cmaes/pull/237)，由目标函数对第二个变量取整并返回残差 `(x, round(z))`。虚线椭圆表示 CMA-ES 的高斯采样分布。

[复现实验](examples/sphere_int.py) · [查看各组数据](assets/sphere-int-seeds.csv)

### 用 pycma 和 cmaes 拟合指数衰减曲线

给定 9 个观测值，需要多少次评估才能找到曲线的初始振幅和衰减率？我们分别为两个库开发了 JANUS 集成方案。蓝色表示各自库中的原生 CMA-ES，橙色表示 JANUS。点击动图可放大查看。

| [pycma · PR #404](https://github.com/CMA-ES/pycma/pull/404) | [cmaes · PR #237](https://github.com/CyberAgentAILab/cmaes/pull/237) |
| --- | --- |
| [![pycma 拟合指数衰减曲线的搜索过程和误差变化](assets/pycma-decay.gif)](assets/pycma-decay.gif) | [![cmaes 拟合指数衰减曲线的搜索过程和误差变化](assets/cmaes-decay.gif)](assets/cmaes-decay.gif) |
| CMA-ES **240** 次 · JANUS **205** 次 | CMA-ES **255** 次 · JANUS **210** 次 |

散点图展示随机种子为 1 时的搜索过程。表中列出 20 组配对实验首次达标所需评估次数的中位数。每代结束时，若最优解的残差平方和不超过 10⁻⁶，则记为达标。所有实验均在 300 次评估内达标。

### 论文结果

论文比较了各算法在相同评估次数下的优化效果。[实验设置](https://arxiv.org/html/2608.22862v1#S5) · [结果图表](assets/results_dashboard.png)

- **黑箱优化基准测试（BBOB）**覆盖 16 个测试函数。CMA-ES 加入 JANUS 后，在 30 维测试中有 11 个函数的平均误差下降，在 100 维和 500 维测试中均有 15 个。
- **无人机路径规划**涉及 1,135 个决策变量。JANUS 的平均路径代价比表现最好的对照算法低 12.8%。
- **多目标优化实验**分别将 JANUS 与 SMS-EMOA 和 AGE-MOEA2 结合。38 个任务中有 12 个任务的性能显著提升，未观察到性能显著下降的情况。本仓库的多目标采样器基于 NSGA-II。

本仓库采用 Apache License 2.0。[许可证](LICENSE) · [声明](NOTICE) · [引用格式](README.md#citation)
