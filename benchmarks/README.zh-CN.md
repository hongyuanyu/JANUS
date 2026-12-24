# JANUS 基准测试

[返回首页](../README.zh-CN.md) · [English](README.md) · [版本记录](../CHANGELOG.md)

## 搜索过程

以下动图用 JANUS 0.4.0 求解正则化最小二乘问题。两种方法使用相同的初始样本和 CMA-ES 实现。JANUS 还会利用每一项平方误差，对照组关闭候选点替换。当前最佳目标值与理论最小值相差不超过 0.001 即为达标。

| 十维问题，每组最多评估 400 次 | 达标组数 | 首次达标所需的评估次数中位数 |
| --- | ---: | ---: |
| JANUS | 21/21 | 41 |
| CMA-ES | 20/21 | 357 |

[首页动图](../assets/janus.gif)展示第 1 和第 10 个参数的变化。图中随机种子为 0，两种方法分别在第 41 次和第 346 次评估时达标。[逐组结果](../assets/janus-seeds.csv)覆盖随机种子 0 至 20。空白表示未达标，计算中位数时排在所有达标组之后。

[![左侧是 100 维搜索的三维投影，右侧依次显示目标值与最优值的差距、各参数的误差和当代候选点排名。](../assets/search_3d.gif)](../examples/search_3d.py)

在 100 维问题中，两种方法从相同的 17 个样本起步。左侧轨迹将历代最优解投影到同一组三个主成分上。右侧三项指标都按原始的 100 维参数计算。[算法原理动图](../assets/how_janus_works.gif)展示了这次搜索中第 10 至 12 代的模型更新过程。

在仓库根目录运行以下命令即可复现。本次使用 Python 3.12、NumPy 2.5.5、Optuna 4.5.0、cmaes 0.13.1，BLAS 使用单线程。

```bash
python -m pip install ".[examples]"
python -m examples.convergence
python -m examples.search_3d
python -m examples.how_janus_works
```

三维图的布局参考了 Architect Labs 的 [Redwood](https://architectlabs.com/blog/redwood) 和 [Frostbite](https://architectlabs.com/blog/frostbite)。

## 实测数据

下表是 JANUS 0.3.7 已记录的实验结果。JANUS、DFO-LS 和信赖域反射法（TRF）使用带符号的残差，CMA-ES 使用残差平方和。数值差分所需的评估也计入预算。

| 任务 | 评估上限 | JANUS | CMA-ES | DFO-LS | 普通 TRF |
| --- | --- | ---: | ---: | ---: | ---: |
| [相机校准](real_world/results/bal_summary.csv)，验证集重投影误差 ↓ | 144 次 | 4.823 像素 | 10.084 像素 | 9.614 像素 | 10.084 像素 |
| [无人机离线定位](flight/results/summary.csv)，平均定位误差 ↓ | 每窗 630 次 | 0.593 米 | 1.204 米 | 0.578 米 | 0.578 米 |
| [NIST 曲线拟合](real_world/results/nist_summary.csv)，达标率 ↑ | 维度的 100 倍 | 67.8% | 42.8% | 97.2% | 97.2% |

相机校准联合拟合 16 台相机的 144 个参数，使用 41,851 个留出观测计算均方根误差。已知稀疏结构时，稀疏 TRF 达到 4.632 像素。无人机定位覆盖 21 次飞行的 100 个时间窗，按飞行统计三维均方根误差再取平均。NIST 的 18 个模型各有两组初值，残差平方和不超过认证值的 101% 即为达标。

[相机与 NIST 实验](real_world/README.md) · [无人机实验](flight/README.md) · [运行耗时](flight/results/timings.csv)

## 测试当前安装的版本

先在仓库根目录安装 JANUS。下列命令会安装额外的测试依赖，将结果放在独立目录中。

```bash
python -m pip install scipy coco-experiment
python benchmarks/bbob.py --output runs/bbob
python benchmarks/bbob.py cma --output runs/bbob
python benchmarks/coupled.py --output runs
python benchmarks/minpack.py --output runs/minpack.csv
python benchmarks/low_rank.py --output runs/low-rank
python benchmarks/nonzero.py runs/nonzero.csv
```

BBOB 和旋转函数只返回总分。MINPACK 对比标量与残差反馈。最后两个脚本分别测试具有低维结构和最低损失非零的情形。[历次对照实验、脚本与原始数据](https://github.com/hongyuanyu/JANUS/tree/22baab09f2e61b27ac975c5b65b8e030d34eac80/benchmarks)
