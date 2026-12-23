# JANUS 0.3.7 局部修正与探索

[English](feedback.md) · [数学推导](../docs/projected-model.zh-CN.md) · [使用说明](../docs/residuals.zh-CN.md) · [逐例数据](results/v037)

**建议在能返回带符号残差的连续单目标任务上使用 0.3.7。** 每代只拟合一次。局部提议刷新历史最佳分数后，才从种群中再拿一个位置，利用新观测修正方向。其余位置继续探索。用户无需指定有效维数、噪声强度或修正步数。这次同时调整了参考点、步长反馈和引导采样的中心，下表比较完整版本。

## 达标需要多少次评估

同一行两版使用相同的初始随机种子和评估上限。中位数包含所有用例，未达标按无穷大计。“达标”按预算结束时实际返回的点计算。“首次”是当前最佳点第一次满足阈值的调用序号，噪声下可能再次失去达标状态。箭头为 0.3.5 → 0.3.7。

| 任务 | 达标数 | 首次达标次数中位数 | 仅旧版达标 | 仅新版达标 |
|---|---:|---:|---:|---:|
| MINPACK，840 例 | 649 → 765 | 566 → 351.5 | 11 | 127 |
| 高维残差，960 例 | 871 → 909 | 43 → 33 | 11 | 49 |
| 全部加 3% 噪声，1,440 例 | 1,068 → 1,167 | 106 → 85 | 115 | 214 |
| 最低损失非零，240 例 | 128 → 130 | 323 → 210.5 | 3 | 5 |

[有界 MINPACK](minpack.py) 包含七个非线性方程组，参数个数为 8、16、32。每批重复 10 次，共四批。平方和降到 10⁻⁸ 即停止，单例预算上限为参数个数的 200 倍。包含未达标用例的完整预算在内，实际调用总数从 1,135,779 降到 782,565，减少 **31.1%**。四批达标数分别为 165 → 192、164 → 189、162 → 189、158 → 195。

第 13、14 组分别从 10/120、58/120 增至 60/120、118/120，合计贡献了净增 116 例中的 110 例。第 8 组从 120/120 降至 119/120。第 11 组通过更多用例，但四批中有三批首次达标的中位调用次数增加了。作为参照，SciPy TRF、CMA-ES 和纯标量 JANUS 分别达标 531、207 和 209 例，差分调用计入预算。[第一批](results/v037/minpack037.csv) · [第二批](results/v037/repeat037.csv) · [追加复验](results/v037/confirm)

## 噪声、维数与失败案例

[高维测试](low_rank.py) 使用 32、100、300 个参数与 4 或 12 个有效方向，每例 300 次评估。相对平方误差阈值为无噪声 10⁻⁸、有噪声 10⁻⁴。优化器按带噪观测选择返回点，验证时才计算其真实误差。噪声标准差为初始残差均方根的指定比例。八类任务在第 50 次评估的达标数从 492 增至 734，第 100 次从 747 增至 871。

六类基础任务全部加入 3% 噪声后，四批达标数分别为 274 → 302、268 → 296、262 → 280 和 264 → 289。按维数合并，每种维数各 480 例。100 维从 318 增至 380 例，300 维从 359 增至 413 例。**32 维从 391 降至 374 例**。32 维首次达标的中位调用次数在四批中均减少，但这不保证最终选中的点更好。[第一批](results/v037/stress) · [第二批](results/v037/replicate) · [追加复验](results/v037/confirm)

[非零最优值测试](nonzero.py) 将恒定误差与有效信号做正交混合，使无噪声损失下界为 0.25。维数为 6、12、24，预算为参数个数的 80 倍。用高于下界的真实损失评分，持续噪声组阈值为 10⁻⁴，其余为 10⁻⁶。饱和响应与耦合链两版各通过全部 60 例。持续噪声组从 5/60 到 10/60。每次有 5% 概率受到强干扰时从 3/60 降至 0/60，超额损失中位数由约 1.27 × 10⁻⁴ 升至 6.23 × 10⁻⁴。在强异常值下，单次观测不足以可靠地选解。[旧版](results/v037/nonzero035.csv) · [新版](results/v037/nonzero037.csv) · [追加复验](results/v037/confirm)

## 接口回归与计算代价

- [Optuna 对照](results/v037/paired_summary.csv)使用 14 类任务，每类 20 个种子。带符号残差的 Rosenbrock 从 216 降至 88.5 次，饱和色卡从 51 降至 23 次。这里统计所有评估点的首次命中，含噪声时与上表的返回点口径不同。[旧版](results/v035/paired035.csv) · [新版](results/v037/paired037.csv)
- 纯标量 [BBOB](results/v037/bbob) 覆盖 24 个函数、4 个维度与 10 个实例，最高预算为 1,000 倍维数。两版均达标 433/960，除版本号外，逐例记录完全一致。该项目用于检查回归。
- [固定预算计时](minimize_time.py)采用单线程 BLAS，取 7 个种子的中位数。5 维满秩残差跑满 500 次由 14.6 增至 18.8 毫秒，40 维 4,000 次由 292 降至 286 毫秒。100 和 300 维低秩任务跑满 300 次分别由 38.7 降至 38.3、260 降至 259 毫秒。[旧版](results/v037/time035.csv) · [新版](results/v037/time037.csv)
- [单独计时](geometry.py)中，1,135 维、300 个独立样本、111 个残差的局部拟合从 32.2 降至 7.08 毫秒，取预热后 11 次的中位数。该例不含引导采样、种群更新或目标计算。局部拟合提速不等于整个搜索同倍提速。[旧版](results/v037/fit035.csv) · [新版](results/v037/fit037.csv)

这些结果来自合成问题。复验更换种子，部分任务共享底层结构。未测量真实设备或生产工作流。

## 复现

在源码目录运行 `python benchmarks/check_feedback.py benchmarks/results/v037` 即可复核已保存的配对、预算、达标数和标量记录。

重新生成数据时使用两个独立环境，分别安装 0.3.5 和 0.3.7 的 `so` 依赖，并使用 0.3.7 的脚本。实测环境为 Python 3.12.16、NumPy 2.5.5、Optuna 4.5.0、cmaes 0.13.1、SciPy 1.18.1 与 COCO 2.8.4。在两个环境中各运行一遍第一组命令。将 VERSION 替换为对应版本号，TAG 替换为 035 或 037。最后运行第二组命令。

要复现[追加的独立种子](results/v037/confirm)，将前三个起始值分别换成 20101、21101、22101，非零最优值测试增加 `--start 23101`，两批 MINPACK 的起始值改成 91 和 101，输出目录换成 `run/confirm`。追加复验只运行高维、噪声、非零最优值与 MINPACK 测试。验证脚本在存在该目录时自动合计。BBOB 和 Optuna 只做一次回归检查。

~~~bash
python benchmarks/low_rank.py VERSION --start 15101 --output run/holdout
python benchmarks/low_rank.py VERSION --stress --start 16101 --output run/stress
python benchmarks/low_rank.py VERSION --stress --start 17101 --output run/replicate
python benchmarks/nonzero.py run/nonzeroTAG.csv
python benchmarks/bbob.py VERSION --first-instance 121 --output run/bbob
python benchmarks/compare_defaults.py --start 1601 --seeds 20 run/pairedTAG.csv
python benchmarks/minimize_time.py run/timeTAG.csv
python benchmarks/geometry.py run/fitTAG.csv
python benchmarks/minpack.py --start 61 --output run/minpackTAG.csv
python benchmarks/minpack.py --start 81 --output run/repeatTAG.csv
~~~

~~~bash
python benchmarks/check_feedback.py run
python benchmarks/validate_bbob.py run/bbob --versions 0.3.5 0.3.7 --first-instance 121
python benchmarks/summarize.py run/paired035.csv run/paired037.csv run/paired_summary.csv
~~~
