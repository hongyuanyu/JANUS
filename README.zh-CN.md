# JANUS · 用 Optuna 做科学计算与黑箱优化

[![在 Colab 运行梁设计示例](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb)
[![OptunaHub 单目标](https://img.shields.io/badge/OptunaHub-CMA--ES-175199)](https://hub.optuna.org/samplers/janus/)
[![OptunaHub 多目标](https://img.shields.io/badge/OptunaHub-NSGA--II-175199)](https://hub.optuna.org/samplers/janus_moo/)
[English](README.md) · [论文](https://arxiv.org/abs/2608.22862)

**一次仿真得到的整条误差曲线，都可以用来决定下一组试验参数。** JANUS 从最近几次评估中估计局部雅可比矩阵，利用 CMA-ES 或 NSGA-II 已有的候选名额生成新解。它无需离线训练，也无需仿真器提供梯度。

[![JANUS 逐步搜索 300 个梁截面，青色表示当前 Pareto 前沿，橙色表示满足挠度限制的最轻方案](assets/janus.gif)](examples/beam_design.ipynb)

**保持挠度上限不变，悬臂梁最多能轻多少？** 在简化模型的一次 300 次评估中，选出的截面比原始梁轻 **28.8%**，梁端挠度同时减少 **22.7%**。打开 Notebook，改变挠度上限，就能从同一批试验里选出其他方案。[运行示例](examples/beam_design.ipynb) · [查看对照结果](#复现对照实验)

## 快速上手

在仓库根目录或解压后的源码包中运行以下命令。多目标版本仅需 Optuna 和 NumPy，CPU 即可运行。只安装库时，也可以在下载的 Wheel 所在目录执行 `python -m pip install janus_optuna-0.2.0-py3-none-any.whl`。

```bash
python -m pip install .
python examples/beam_design.py
```

本地运行 Notebook 时，请安装 Matplotlib，再用 Jupyter 打开 [beam_design.ipynb](examples/beam_design.ipynb)。也可以在 Colab 中打开 Notebook，把 `janus_optuna-0.2.0.tar.gz` 源码包上传到运行时，再运行全部单元格。

单目标版本使用 PyTorch 和 EvoTorch。以下示例从五个示意温度读数反推环境温度和冷却时间常数。

```bash
python -m pip install ".[so]"
python examples/cooling.py
```

| 手头的问题 | 调用方式 | 参考代码 |
| --- | --- | --- |
| 最小化拟合误差或最大化一个分数 | `JanusSampler(seed=0)`，以 CMA-ES 为基础 | [冷却曲线](examples/cooling.py) · [平移球函数](examples/single_objective.py) |
| 权衡多个指标，各自指定最大化或最小化 | `JanusMooCmixSampler(seed=0)`，以 NSGA-II 为基础 | [悬臂梁设计](examples/beam_design.py) · [ZDT1 风格测试](examples/multi_objective.py) |

### 接入自己的模型

保留 Optuna 的 `trial.suggest_*` 和目标函数返回值，用 `sampler=` 传入采样器。下面用直线拟合示范。把预测公式换成你的仿真器，再替换观测值即可。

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

- **有分项误差**时，每次以固定顺序记录等长、非负、有限的损失向量。有正负号的残差先平方。只有总分时可省略 `component_losses`，本仓库版本会用历史分数拟合局部模型。
- **有多个目标**时，返回元组，在 `directions` 中逐个指定方向，通过 `study.best_trials` 查看互不支配的方案。[混合方向示例](README.md#bring-your-own-objective)
- **参数空间**至少需要两个跨试验共有的可变数值参数。单目标版本对其他参数使用独立采样。多目标版本在共有参数包含类别变量时，由 NSGA-II 生成候选解。

### 通过 OptunaHub 加载

两个采样器均已被 OptunaHub 收录。注册表与本仓库分别发布。需要 **v0.2.0 的 Pareto 方向修复与单目标标量回退**时，请使用上面的仓库安装方式。[单目标条目](https://hub.optuna.org/samplers/janus/) · [多目标条目](https://hub.optuna.org/samplers/janus_moo/)

```bash
python -m pip install optunahub optuna numpy
```

```python
import optunahub

moo = optunahub.load_module(package="samplers/janus_moo")
sampler = moo.JanusMooCmixSampler(seed=0)
```

使用注册表中的单目标采样器时，还需安装 `torch` 和 `evotorch`，再加载 `optunahub.load_module(package="samplers/janus").JanusSampler`。

## AI for Science

- **物理参数反演**　冷却模型对每个观测时刻都产生一个误差。示例记录各时刻的误差平方，以均方误差作为目标。可以替换为光谱、传感器或其他时间序列观测。[冷却曲线拟合](examples/cooling.py)
- **工程逆向设计**　固定材料、长度和载荷，改变矩形截面的宽度和高度。Notebook 同时估计相对质量和挠度，并用解析解检验结果。在原始挠度上限下，理论最小质量约为原始质量的 63%。[悬臂梁设计](examples/beam_design.ipynb)

<details>
<summary>使用 Optuna 的已发表研究，以及可以尝试的 JANUS 目标函数</summary>

以下研究使用了 Optuna。最后一列是将 JANUS 用于同类问题的实验建议。

| 方向 | 已发表的 Optuna 应用 | 可记录的分项损失 |
| --- | --- | --- |
| 材料科学 | [有机材料带隙预测](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575) | 同一组验证材料各自的带隙预测误差平方 |
| 天文学 | [PICZL 活动星系核红移估计](https://doi.org/10.1051/0004-6361/202452361) | 各红移区间的验证误差 |
| 热物理 | [建筑温度与制冷需求预测](https://doi.org/10.1016/j.jobe.2025.114392) | 各时刻的温度残差平方 |

</details>

## 复现对照实验

```bash
python examples/beam_design.py --compare 10 --trials 300
```

两个采样器使用相同的目标函数、参数范围、种群大小 32 和种子 0–9，每组各评估 300 次。JANUS 在前 100 次试验后以 0.05 的概率替换候选解。评分取相对挠度不超过 1 的方案中最小的相对质量，越低越好。脚本逐对报告结果，并列出可行配对数。

| Python 3.12 · Optuna 4.5.0 · NumPy 2.5.5 | 平均相对质量 | 找到可行解的次数 |
| --- | ---: | ---: |
| NSGA-II | 0.69203 | 10/10 |
| JANUS + NSGA-II | 0.68935 | 10/10 |

JANUS 在 3 组中找到了更轻的方案，3 组持平，4 组更重。两者平均值接近。这个指标只考察指定挠度下的设计选择。首页动画使用种子 0，图中减重的比较对象是原始梁。

## 论文结果

在相同评估预算下，论文报告 JANUS 在 30、100、500 维 BBOB 上分别有 11、15、15 个函数优于 CMA-ES，测试函数共 16 个。1,135 维路径规划任务的平均代价较最强基线低 12.8%。在 38 个多目标任务中，SMS-EMOA / AGE-MOEA2 获得 12 项显著改善，论文未报告显著退化。这里的 Optuna 多目标实现使用 NSGA-II。[实验协议](https://arxiv.org/html/2608.22862v1#S5) · [结果图表](assets/results_dashboard.png) · [方法与参数](README.md#how-janus-works) · [引用](README.md#citation)

本仓库采用 Apache License 2.0。[许可证](LICENSE) · [声明](NOTICE)
