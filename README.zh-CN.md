# JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization

[![在 Colab 中运行悬臂梁设计示例](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb)
[![OptunaHub 单目标](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub 多目标](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[English](README.md) · [论文](https://arxiv.org/abs/2608.22862)

**JANUS 可用于物理参数反演、仿真模型校准和工程设计优化。** 以拟合冷却曲线为例，两组参数的均方误差可能相近，但一组在降温初期偏差较大，另一组在接近热平衡时偏差较大。保留每个观测点的误差，就能看出调整参数对曲线各段的影响。

JANUS 根据近期的试验结果估计局部雅可比矩阵，据此为 CMA-ES 或 NSGA-II 生成部分候选解。它无需离线训练，不依赖仿真模型的梯度，也不增加仿真次数。单目标和多目标采样器均可在 Optuna 中使用，已由 OptunaHub 收录。

[快速上手](#快速上手) · [三维搜索轨迹](#在三维空间中观察-100-维搜索轨迹) · [算法原理](#janus-如何生成候选解) · [AI for Science](#ai-for-science) · [RSI 研究方向](#rsi-研究方向) · [对照实验](#复现对照实验) · [论文结果](#论文结果)

[![橙色为 JANUS，青色为 CMA-ES。两种方法在同一参数空间中搜索，分别在第 81 次和第 357 次评估时达到目标精度。](assets/janus.gif)](examples/convergence.py)

**达到相同精度，JANUS 用了 81 次评估，CMA-ES 用了 357 次。** 这是一个 10 维正则化最小二乘问题，目标是将函数值与理论最优值的差降到 0.001 以内。动图展示的是随机种子为 0 时的搜索过程。[查看 21 组对照实验](#单目标收敛对比)

横轴和纵轴分别表示第 1 个和第 10 个参数的取值。小点代表已评估的候选解，大点代表两种方法各自找到的当前最优解。画面逐步放大，虚线交点标出理论最优解的位置。误差按全部 10 个参数计算。

## 快速上手

在仓库根目录或解压后的源码目录中，根据要运行的示例选择安装方式。

**多目标优化**只依赖 Optuna 和 NumPy。运行下面两条命令即可安装 JANUS 并在 CPU 上运行悬臂梁设计示例。

```bash
python -m pip install .
python examples/beam_design.py
```

**单目标优化**还需要 PyTorch 和 EvoTorch。下面的示例用五个时刻的温度数据拟合冷却曲线，估计环境温度和冷却时间常数。

```bash
python -m pip install ".[so]"
python examples/cooling.py
```

如果已下载 Wheel 安装包，可在文件所在目录执行 `python -m pip install janus_optuna-0.2.0-py3-none-any.whl` 安装基础版。

要查看悬臂梁的优化过程，可以在本地安装 Matplotlib，用 Jupyter 打开示例。也可以在 Colab 中打开示例，将源码包 `janus_optuna-0.2.0.tar.gz` 上传至“文件”面板，再运行所有单元格。[悬臂梁设计 Notebook](examples/beam_design.ipynb)

| 优化目标 | 采样器 | 示例 |
| --- | --- | --- |
| 优化单个指标，例如使拟合误差最小 | `JanusSampler`（基于 CMA-ES） | [冷却曲线拟合](examples/cooling.py) · [平移球函数](examples/single_objective.py) |
| 同时优化多个指标，例如减小梁的质量和挠度 | `JanusMooCmixSampler`（基于 NSGA-II） | [悬臂梁设计](examples/beam_design.py) · [基于 ZDT1 的测试问题](examples/multi_objective.py) |

### 接入自己的模型

如果已有 Optuna 目标函数，在调用 `optuna.create_study` 时通过 `sampler` 参数指定 JANUS 采样器即可。

下面的示例用三个观测点拟合一条直线。目标函数返回均方误差，同时用 `component_losses` 记录每个点的残差平方。换用自己的模型时，按需修改待估参数、预测公式和观测数据。

```python
import numpy as np
import optuna
from janus_optuna import JanusSampler

def objective(trial):
    slope = trial.suggest_float("slope", -5.0, 5.0)
    offset = trial.suggest_float("offset", -2.0, 2.0)
    prediction = slope * np.array([0.0, 1.0, 2.0]) + offset
    errors = (prediction - np.array([1.0, 2.9, 5.1])) ** 2
    trial.set_user_attr("component_losses", errors.tolist())
    return float(errors.mean())

study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=200)
print(study.best_params, study.best_value)
```

- **分项损失**应为非负的有限数，每次试验记录的项数和顺序应保持一致。如果只有一个总分，可省略 `component_losses`，JANUS 会根据近期的目标函数值拟合局部模型。
- **多目标优化**时，让目标函数返回元组，在 `directions` 中依次指定每个目标的优化方向。例如，`["minimize", "maximize"]` 表示第一个指标越小越好，第二个越大越好。优化结束后，用 `study.best_trials` 查看帕累托前沿上的方案。[完整示例](README.md#bring-your-own-objective)
- **搜索空间**中至少要有两个参与优化的数值参数，在每次试验中都使用相同的名称和取值范围，JANUS 才能估计局部几何特征。单目标采样器对其余参数独立采样。多目标优化时，如果各次试验共有的参数中包含类别变量，则由 NSGA-II 生成候选解。

### 通过 OptunaHub 加载

OptunaHub 已收录两款 JANUS 采样器，版本可能与本仓库不同。[单目标采样器](https://hub.optuna.org/samplers/janus/) · [多目标采样器](https://hub.optuna.org/samplers/janus_moo/)

本仓库的 **v0.2.0** 修正了帕累托支配关系的判断逻辑。即使目标函数只返回一个总分，单目标采样器也能利用历史数据指导下一次采样。如需这些改进，请按上文说明安装本仓库的版本。

以下命令和代码演示如何从 OptunaHub 加载多目标采样器。

```bash
python -m pip install optunahub optuna numpy
```

```python
import optunahub

moo = optunahub.load_module(package="samplers/janus_moo")
sampler = moo.JanusMooCmixSampler(seed=0)
```

如果要加载单目标采样器，请先安装 `torch` 和 `evotorch`，再调用 `optunahub.load_module(package="samplers/janus").JanusSampler` 获取采样器类。

## 在三维空间中观察 100 维搜索轨迹

从第一个候选解达标，到整批 17 个候选解全部达标，需要多少代？我们把最小二乘问题从 10 维扩展到 100 维，让两种方法从相同的 17 个样本出发。蓝线表示两条轨迹重合的部分。分开后，橙线代表 JANUS，青线代表 CMA-ES。

[![左侧是三维搜索轨迹，右侧依次显示目标函数值与最优值的差距、最优解中各参数的精度，以及当代 17 个候选解的达标情况。](assets/search_3d.gif)](examples/search_3d.py)

左侧的轨迹由每代结束时的历史最优解连成。右侧三幅图都基于**完整的 100 维数据**。

- **什么时候首次达标？** 上图记录迄今最小的目标函数值与理论最优值之差。在这次实验中（随机种子为 0），JANUS 在**第 341 次评估**时首次将差距降至 0.001 以内，CMA-ES 用了 **2,523 次评估**。
- **有多少个参数接近最优值？** 中图的每个方格对应当前最优解中的一个参数。参数的绝对误差不超过 0.01 时，方格就会亮起。第 21 代结束时，JANUS 亮了 **91 格**，CMA-ES 亮了 **4 格**。
- **这一代有多少个候选解达标？** 下图将两种方法各自的 17 个候选解从好到差排列。浅蓝色区域内的实心点表示达标。第 21 代，JANUS 只有 1 个候选解达标。又过了 **85 代**，到第 106 代，17 个候选解首次全部达标。[查看 JANUS 如何生成候选解](#janus-如何生成候选解)

<details>
<summary>三维投影原理与复现方法</summary>

两种方法各运行 150 代，每代评估 17 个候选解。[脚本](examples/search_3d.py)在搜索结束后对每个参数的误差加权，使其平方和等于目标函数值与最优值之差。随后将两种方法的 5,100 个样本合并，做一次主成分分析（PCA）。前三个主成分解释了总方差的 42.9%。画面旋转时，投影坐标系保持不变。

浅蓝色球体是目标区域的投影。轨迹进入球内时，其余 97 个方向上的误差仍可能较大。判断是否达标，要看右上角的曲线是否降至虚线处或以下。

每个参数的取值范围都是 [0, 1]，所以中图的误差限 0.01 相当于整个取值范围的 1%。每次找到更好的解，方格都会重新着色，亮起的格子也可能变少。上图和下图使用同一个达标标准，即目标函数值与理论最优值之差不超过 0.001。下图在虚线以下使用线性刻度，以上使用对数刻度。理论最优解只用于事后分析。

```bash
python -m pip install ".[examples]"
python -m examples.search_3d
```

图表布局参考了 Architect Labs 的 [Redwood](https://architectlabs.com/blog/redwood) 和 [Frostbite](https://architectlabs.com/blog/frostbite)。

</details>

## AI for Science

**物理参数反演**

拟合冷却曲线时，可以按观测时刻记录温度残差的平方。同样的方法也适用于光谱拟合，按波长记录各点的残差平方即可。[冷却曲线拟合](examples/cooling.py)

**结构优化**

[![悬臂梁截面优化过程。青色点表示当前的帕累托前沿，橙色点表示目前找到的满足挠度要求的最轻方案。](assets/beam_design.gif)](examples/beam_design.ipynb)

如何在满足刚度要求的前提下减轻悬臂梁的自重？保持材料、长度和载荷不变，只调整矩形截面的宽度和高度，两者均可取原尺寸的 0.5 至 2 倍。在自由端挠度不超过原设计值的条件下，这个简化模型的理论减重上限为 **37.0%**。

经过 300 次评估，JANUS 找到的方案比原设计**减重 28.8%，自由端挠度减小 22.7%**。在 Notebook 中调整挠度上限，就能从已有结果中重新筛选方案。[运行示例](examples/beam_design.ipynb) · [查看对照实验](#悬臂梁设计对比)

<details>
<summary>材料科学、天文学和热物理中的 Optuna 应用</summary>

以下研究使用了 Optuna。若要在同类问题中试用 JANUS，可以参考最后一列设置分项损失。

| 方向 | 已发表的 Optuna 应用 | 可记录的分项损失 |
| --- | --- | --- |
| 材料科学 | [有机材料带隙预测](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575) | 按材料记录带隙预测误差的平方 |
| 天文学 | [PICZL 活动星系核红移估计](https://doi.org/10.1051/0004-6361/202452361) | 各红移区间的验证误差 |
| 热物理 | [建筑温度与制冷需求预测](https://doi.org/10.1016/j.jobe.2025.114392) | 各时刻的温度残差平方 |

</details>

## RSI 研究方向

**JANUS 能否逐步提高给自己调参的能力？** 目前，JANUS 能根据已完成的试验调整后续的搜索方向。我们希望进一步研究递归自我改进（Recursive Self-Improvement，RSI），下面是一种实验设计。

1. 用一个 `JanusMooCmixSampler` 为另一个同类采样器调参，调整 JANUS 生成候选解的概率（`cmix_prob`）和采样步长（`cmix_sigma`）。
2. 在 ZDT 系列多目标测试问题上筛选参数。下一轮，让采用这组参数的采样器接手调参工作。
3. 用未参与参数筛选的悬臂梁设计问题检验效果。让新旧两个版本分别从相同的初始配置出发，在相同的评估次数下完成调参。用多组随机种子重复实验，比较调参前后满足挠度要求的最轻方案能减重多少。[RSI 评估方法参考](https://arxiv.org/abs/2610.27610)

## 复现对照实验

### 单目标收敛对比

```bash
python -m pip install ".[examples]"
python -m examples.convergence
```

[脚本](examples/convergence.py)用 21 个随机种子（0 到 20）重复实验。每组中，两种方法使用相同的初始样本、参数范围和 CMA-ES 实现，各评估 400 次。基线关闭了 JANUS 的候选解替换功能。以下结果来自 CPU 环境，使用 Optuna 4.5.0、PyTorch 2.15.0 和 EvoTorch 0.6.1。

| 方法 | 达到目标精度的组数 | 首次达标所需评估次数的中位数 |
| --- | ---: | ---: |
| JANUS | 21/21 | 81 |
| CMA-ES | 20/21 | 338 |

按 21 组实验的中位数计算，在这个算例中使用 JANUS，达到同一精度所需的评估次数减少了 **76%**。计算中位数时，CMA-ES 未达标的那一组按超过 400 次处理。实际运行时间还取决于每次评估和生成候选解的耗时。

### 悬臂梁设计对比

```bash
python examples/beam_design.py --compare 10 --trials 300
```

脚本使用 10 个随机种子（0 到 9），每个种子下分别运行一次 NSGA-II 和 JANUS + NSGA-II。两种算法使用相同的目标函数和参数范围，种群规模均为 32，每次运行评估 300 个候选解。从第 101 次评估开始，JANUS 以 5% 的概率替换 NSGA-II 生成的候选解。

每次运行结束后，从满足挠度要求的方案中选出最轻的一个。用它的质量除以原设计的质量，得到**相对质量**，数值越小越好。计算平均值时，只计入两种算法都找到可行解的实验组。

实验环境为 Python 3.12、Optuna 4.5.0 和 NumPy 2.5.5。

| 算法 | 平均相对质量 | 找到可行解的组数 |
| --- | ---: | ---: |
| NSGA-II | 0.69203 | 10/10 |
| JANUS + NSGA-II | 0.68935 | 10/10 |

两种算法找到的方案平均质量接近。逐组比较，JANUS + NSGA-II 在 3 组中找到了更轻的方案，NSGA-II 在 4 组中找到了更轻的方案，其余 3 组持平。悬臂梁动图展示的是随机种子为 0 时的结果，减重比例以原设计为基准。

## 论文结果

论文比较了各算法在相同评估次数下的优化效果。[实验设置](https://arxiv.org/html/2608.22862v1#S5) · [结果图表](assets/results_dashboard.png)

- **黑箱优化基准测试（BBOB）**覆盖 16 个测试函数。CMA-ES 加入 JANUS 后，在 30 维测试中有 11 个函数的平均误差下降，在 100 维和 500 维测试中均有 15 个。
- **无人机路径规划**涉及 1,135 个决策变量。JANUS 的平均路径代价比表现最好的对照算法低 12.8%。
- **多目标优化实验**分别将 JANUS 与 SMS-EMOA 和 AGE-MOEA2 结合。38 个任务中有 12 个任务的性能显著提升，未观察到性能显著下降的情况。本仓库的多目标采样器基于 NSGA-II。

## JANUS 如何生成候选解

下面回放[100 维搜索](#在三维空间中观察-100-维搜索轨迹)的第 13 至 21 代。每评估一个候选解，中间的空心标记就会填上颜色，右侧同步显示评估结果。深色阶梯线记录迄今找到的最优结果。橙色方块对应第 205、273 和 341 次评估。

[![从历史残差估计雅可比矩阵，用它生成精修点和探索点，再将评估结果写回历史记录。](assets/how_janus_works.gif)](examples/how_janus_works.py)

JANUS 在**第 13、17、21 代**重新估计雅可比矩阵。更新时，JANUS 用高斯–牛顿法生成 1 个精修点（橙色），再沿曲率较小的方向生成 7 个探索点（蓝色），其余 9 个候选解由 CMA-ES 生成（青色）。两次更新之间，JANUS 沿用上一次估计的曲率信息生成 7 个探索点，CMA-ES 生成 10 个候选解。**每代始终只评估 17 个候选解。**

每次重新拟合雅可比矩阵和完成随后的首次评估时，动图都会短暂停留。左侧的残差热图按代排列，每格显示该代所有候选解在 10 个残差分量上的平均值。雅可比矩阵热图的每格显示一个 10 × 10 区块的均值，计算时保留正负号。求解器仍使用完整矩阵。

安装示例依赖后，运行 `python -m examples.how_janus_works` 即可生成动图。[回放脚本](examples/how_janus_works.py) · [静态原理图与公式](assets/method.png) · [参数说明](README.md#how-janus-works) · [论文引用格式](README.md#citation)

本仓库采用 Apache License 2.0。[许可证](LICENSE) · [声明](NOTICE)
