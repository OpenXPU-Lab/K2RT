# KL1 Q8_0 投影控制实验

原始 v0.4 镜像是 `full`。控制入口从同源生成，沿用 4×16 启动几何、10 个参数字和逐 K 顺序 FP32 乘加。每个样本对比独立 CPU 标量结果并核对完整护栏和输出步距空位。

| 入口 | 对照 | 唯一可测差异及联动 |
|---|---|---|
| `reuse` | 同重复权重的 `full` | 每 32 个输出只从 GM 搬一次 4352 B 的 Q8_0 面板，保留原序解包、激活和 FP32 计算。 |
| `decoded` | `reuse` | 同样每组一次 GM2LM，使用已展开的 4096 B FP32 面板。量化值提取、尺度转换和尺度乘法去除，局部数据布局与指令调度也改变。 |
| `dup` | 同变化权重的 `full` | 两对相邻的 SIMD 乘法和加法使用同一组操作数并写同一输出。联合反映额外向量算术、LM 访问及依赖。 |
| `workers32`、`workers16` | 同变化权重的 `full` | 每 cluster 启用前 8 或 4 个 core。K≤2048 解码随工人数改变激活搬运；窄 N 的任务分布也会改变。 |

重复权重按输出行使用不同的 32 元素块，沿 K 重复，激活在 token 与 K 维均变化。该构造可在保留投影精确输出的情况下压缩重复权重的 GM 搬运，不能作为任意 Q8_0 权重的产品布局。时序为已驻留的一次发射和显式等待。逻辑 GM 字节与逻辑工人数不能换算成物理 HBM 流量或硬件占用率。

在两个空 `/tmp` 的离线容器内各运行 `/src/tensor/perf_controls/build.sh ARCHIVE OUT`。随后设置 `PYTHONPATH` 为 `src` 并运行 `python -B tensor/perf_controls/review.py COLD_A COLD_B FROZEN_SIMD_V2 REVIEW_JSON`。运行 `host-check.sh` 回放全量数值和逻辑搬运次数。

由窗口负责人执行 `machine/controls05.py qualify TAG` 和 `machine/controls05.py sweep TAG --qualified QUALIFICATION_TAG`。两轮均可用 `--dry-run` 检查物理发射数。候选窗口用 `--shape square`、`--shape narrow`、`--shape long-k` 限定覆盖。`summarize.py RECEIPT_JSON` 验证回执输出哈希并按每对先后分别报告时序。

同一 harness 对照 lane 布局时，保留 `Fixture.x`、`Fixture.expected` 和输出步距，将 `Fixture.panel` 去掉首尾保护区后的有效载荷经 `compiler.v04.q8_lanes.encode` 无损转置，为该入口单独上载。使用已审查的 `k2rt_perf_q8_decode` 或 `k2rt_perf_q8_prefill` 镜像。视觉逐点卷积试验可用 N=256、K=128、T=32，分别对应输出通道、输入通道和空间位置；一般矩阵可用 N=3072、K=768、T=13。加入形状前先核对参数上限、发射计数和相同 FP32 参考。
