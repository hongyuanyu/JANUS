# JANUS changelog · 版本记录

[README](README.md) · [中文首页](README.zh-CN.md) · [0.4.0 guide](docs/minimize.md) · [0.4.0 使用指南](docs/minimize.zh-CN.md)

| Version | What changed | 主要变化 |
| --- | --- | --- |
| **[0.4.0](docs/minimize.md)** | Added `janus_opt.minimize`, initial points, target stopping, callbacks and batch evaluation. | 新增独立入口 `janus_opt.minimize`，支持指定起点、达标即停、回调和批量评估。 |
| [0.3.7](https://github.com/hongyuanyu/JANUS/blob/d00c32c2f1e8d8ea1b19e9567d7841a61bb75d23/benchmarks/feedback.md) | Refine a successful step using its observed residuals. Handle rank-deficient fits. | 用刷新最优值后的残差继续修正，改进秩不足时的拟合。 |
| [0.3.5](https://github.com/hongyuanyu/JANUS/blob/885deca5cffdf920fc85a658cc3c1fa1d04d6774/benchmarks/projection.md) | Unified early and full-rank corrections in one projected model. | 用同一个投影模型处理样本不足与参数空间已充分覆盖的情形。 |
| [0.3.4](https://github.com/hongyuanyu/JANUS/blob/db3f0b3a8364e4c16769f090ca5d3481fbdf7d45/benchmarks/low-rank.md) | Use signed residual differences before samples span every parameter direction. | 样本较少时，利用带符号的残差变化提前估计修正方向。 |
| [0.3.3](https://github.com/hongyuanyu/JANUS/blob/7a663129968345ee23f37173d38afcf83d91a536/benchmarks/joint-search.md) | Accelerated initialization and added joint probes for stalled searches. | 加快高维初始化，搜索停滞时可同时调整多个参数。 |
| [0.3.2](https://github.com/hongyuanyu/JANUS/blob/296d1593832ffcacd58918b2efad78c6c14cbd57/benchmarks/restarts.md) | Added budget-aware restarts for continuous scalar objectives. | 连续标量搜索停滞时，可在剩余预算内重启。 |
| [0.3.1](https://github.com/hongyuanyu/JANUS/blob/e54dc5140d032149d65cb6125cb2d31060adc90b/benchmarks/validation.md) | Improved the scalar model and stabilized default settings. | 改进标量拟合，调整默认参数。 |
| [0.3.0](https://github.com/hongyuanyu/JANUS/tree/ca1a50a5eeeb48c558f1709d02b24a71561f9e97) | Introduced `minimize` and automatic model selection. | 引入 `minimize`，根据反馈类型自动选择模型。 |
| [0.2.0](https://github.com/hongyuanyu/JANUS/tree/00b348c301ddd93e4de44dec3df05753a8c9c010) | Added signed residuals, switched to NumPy-based CMA-ES and added Ray Tune support. | 支持带符号残差，改用基于 NumPy 的 CMA-ES，增加 Ray Tune 接口。 |
| [0.1.0](https://github.com/hongyuanyu/JANUS/tree/67d8639dde9ed3eb9e2c6c64825adc87088e767b) | Introduced the CMA-ES and NSGA-II samplers for Optuna. | 提供基于 CMA-ES 和 NSGA-II 的 Optuna 采样器。 |

[Archived benchmarks · 历史实验与原始数据](https://github.com/hongyuanyu/JANUS/tree/22baab09f2e61b27ac975c5b65b8e030d34eac80/benchmarks)
