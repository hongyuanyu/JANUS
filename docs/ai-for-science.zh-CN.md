# JANUS 在 AI for Science 中的应用

[返回首页](../README.zh-CN.md) · [English](ai-for-science.md) · [RSI 研究设想](rsi.zh-CN.md)

第一个示例用五次测温数据估计冷却模型的参数。第二个示例通过调整悬臂梁的截面尺寸，在满足挠度要求的前提下减轻梁的自重。请在仓库根目录或解压后的源码目录中运行命令。

## 从冷却曲线反推物理参数

两条冷却曲线的均方误差可能相近，但一条在降温初期偏差较大，另一条在接近热平衡时偏差较大。[冷却曲线拟合示例](../examples/cooling.py)用 `component_losses` 记录各观测时刻的温度残差平方。JANUS 据此估计环境温度和冷却时间常数对曲线各段的影响。

```bash
python -m pip install ".[so]"
python examples/cooling.py
```

脚本会输出估计的环境温度、冷却时间常数和均方根误差。拟合光谱时也可以采用类似做法，按波长记录各点的残差平方，并在每次试验中保持相同的顺序。

## 优化悬臂梁截面

在自由端挠度不超过原设计值的条件下，悬臂梁能减重多少？[悬臂梁设计示例](../examples/beam_design.py)保持材料、长度和载荷不变，只调整矩形截面的宽度和高度。

[![悬臂梁截面优化过程。青色点表示当前的帕累托前沿，橙色点表示目前找到的满足挠度要求的最轻方案。](../assets/beam_design.gif)](../examples/beam_design.ipynb)

青色点表示当前的帕累托前沿，橙色点表示满足挠度要求的最轻方案。随机种子为 0 时，经过 300 次评估，JANUS 找到的方案比原设计**减重 28.8%，自由端挠度减小 22.7%**。

```bash
python -m pip install .
python examples/beam_design.py
```

设截面的宽度和高度分别为原来的 $w$ 倍和 $h$ 倍，两者的取值范围均为 $[0.5, 2]$。相对质量为 $wh$，相对挠度为 $1/(wh^3)$。当相对挠度不超过 1 时，相对质量的理论最小值为 $2^{-2/3}$，即在这个简化模型中最多可减重 **37.0%**。

在 [Notebook](../examples/beam_design.ipynb) 中调整挠度上限，就能从已有结果中重新筛选方案。在本地运行时，请安装 Matplotlib 并用 Jupyter 打开。也可以在 [Colab](https://colab.research.google.com/github/hongyuanyu/JANUS/blob/main/examples/beam_design.ipynb) 中打开，将源码包 `janus_optuna-0.2.0.tar.gz` 上传至“文件”面板，再运行所有单元格。

### 悬臂梁设计对比

```bash
python examples/beam_design.py --compare 10 --trials 300
```

[对照实验](../examples/beam_design.py)使用 10 个随机种子（0 到 9），每组分别运行 NSGA-II 和加入 JANUS 的 NSGA-II。两者使用相同的目标函数和参数范围，种群规模均为 32，每次运行评估 300 个候选解。从第 101 次评估开始，JANUS 以 5% 的概率替换 NSGA-II 生成的候选解。

每次运行结束后，从满足挠度要求的方案中选出最轻的一个。用它的质量除以原设计的质量，得到**相对质量**，数值越小越好。计算平均值时，只计入两种算法都找到可行解的实验组。

| 算法 | 平均相对质量 | 找到可行解的组数 |
| --- | ---: | ---: |
| NSGA-II | 0.69203 | 10/10 |
| JANUS | 0.68935 | 10/10 |

两种算法找到的方案平均质量接近。逐组比较，JANUS 在 **3 组**中找到了更轻的方案，NSGA-II 在 **4 组**中找到了更轻的方案，其余 **3 组**持平。动图中的减重比例以原设计为基准。实验环境为 Python 3.12、Optuna 4.5.0 和 NumPy 2.5.5。

## 其他科研应用

以下研究使用了 Optuna。如果想在同类问题中试用 JANUS，可以参考最后一列设置分项损失。

| 方向 | 已发表的 Optuna 应用 | 可记录的分项损失 |
| --- | --- | --- |
| 材料科学 | [有机材料带隙预测](https://www.sciencedirect.com/science/article/abs/pii/S0927025623000575) | 按材料记录带隙预测误差的平方 |
| 天文学 | [PICZL 活动星系核红移估计](https://doi.org/10.1051/0004-6361/202452361) | 各红移区间的验证误差 |
| 热物理 | [建筑温度与制冷需求预测](https://doi.org/10.1016/j.jobe.2025.114392) | 各时刻的温度残差平方 |
