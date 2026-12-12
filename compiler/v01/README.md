# 静态张量图和离线执行

`graph.py` 接收调用者按依赖拓扑排序的 SSA 图。`Tensor` 记录 1–4 维静态正尺寸、dtype、元素步幅及起始偏移。外部存储可为连续、带填充或零步幅的只读视图。`span_bytes` 是从根存储开头到最后一个被引用字节的跨度，`logical_bytes` 是密集逻辑载荷。支持 `i8`、`i32`、`bf16` 和 `f32`。分配和计算前校验签名、数据依赖与整数归约上界。

| 算子 | 可执行合同 |
| --- | --- |
| `dot_i8` | `[M,K] × [N,K] → [M,N]`。I8 全符号范围，I32 精确归约。宿主按 K=128 切分并保留尾块长度。 |
| `requantize` | I32 与 `[N]` per-channel 右移。中点远离零，钳至 `[-128,127]`。 |
| `row_absmax`、`row_scale`、`quantize` | BF16/FP32 矩阵逐行 absmax，FP32 计算尺度 `peak/127` 和倍率 `127/peak`，动态 I8 量化向最近偶数取整。零行尺度与量化值均为零。 |
| `dequantize` | I32 先转 FP32，再乘 BF16 通道尺度。随后乘 token 尺度，带偏置时执行 FP32 FMA，输出 BF16 RNE。 |
| `transpose` | 任意支持秩的轴置换。宿主保留原缓冲，编译期预计算常量的视图元数据。 |
| `add`、`mul`、`relu` | FP32，二元运算支持后轴对齐的广播。 |
| `softmax` | 2–4 维 FP32 末轴减最大值后归一化。可选可广播的二值 I8 保留掩码。被屏蔽值及全屏蔽行输出精确 `+0`。 |
| `rms_norm` | 2–4 维 FP32 末轴 RMSNorm。通道权重为最后一维长度的向量，epsilon 为正 FP32 标量。 |

`compile_graph` 为宿主生成命令、别名、闭区间使用期及 64 B 计量的暂存槽大小。输入使用调用者的只读字节，输出固定到最后读回。一个 dot 仅在其唯一消费者是 `requantize` 或 `dequantize` 时合并，中间 I32 无需写入槽。IREE 从同一 SSA 生成 MLIR linalg，由 IREE 自己决定 Stream 分区及融合。两条执行入口的实际统计和编译计划分别保存。

| 入口 | 资源与验证 |
| --- | --- |
| `reference.execute` | 纯标准库 CPU 实现，按 Tensor 视图读入，使用计划暂存槽并报告同步调用和实际字节。暂存槽计数仅覆盖计划张量槽。 |
| `iree.execute` | 在参考验证后的输入域执行 LLVM CPU VMFB，显式使用 `local-sync`，在输入边界密集化非连续布局。报告实际宿主入口和输出字节、Stream 静态 dispatch 数。HAL 分配与运行时 dispatch 计数暂缺。 |
| `fixed.static_handoff` | 单行固定数字分类签名转交既有 `compiler/import_stream.py`，检查数值正文、绑定、临时区间、输出依赖和编排。通用 KL1 / IREE K200 目标会在 `compile_graph` 拒绝。 |
| `fixed.run_cpu_owner` | 可选宿主 CPU mock。既有 Rust `k2rt_q_get_api`、`k2rt_queue_get_api` 管理分配、上传、批量提交、等待与释放。计算使用从现有 `tools/kl1/lower.py` 生成的 CPU LLVM 算术，外部回调仅对宿主堆工作。 |
| `chain_adapter.adapt_chain` | 将单动态输入、单终端输出且无 SSA 别名的线性命令序列绑定为现有 `ChainQueue` 的 `Stage`。每阶段直接读取绑定在目标 mock 域的原始权重和常量字节，使用同一宿主数值执行器。 |

接口与离线命令见 [子图示例](../../examples/subgraphs/README.md)。矩阵转置用于只读输入和中间值，尚未扩展到可写重叠张量。动态形状、设备选核、异步事件、物理 HBM 峰值、完整模型 serving 及超出表内的算子均无本轮实现或验收。
