# K2RT v0.2 离线 Tensor SSA

`Builder` 构造张量输入、原始常量和 SSA 算子。输入规格支持整数维和共享符号维，dtype 包括 `u8`、`i8`、`i32`、`i64`、`f16`、`f32`。只读输入允许元素步幅和根缓冲偏移。编译器从实参绑定符号，推导形状、dtype、布局、跨度和只读别名。死值无分配，实参形状、步幅和类型在运行时重新核对。

`Compiler.compile` 生成具体签名计划，并按图结构、常量摘要、运行签名、融合状态、额外输出和 kernel 注册表修订缓存。可变数组常量先快照。只读 mmap 常量保留文件映射且逐张量计算原字节摘要，调用者需要维持固定的底层文件。常量转置和密集形状转换共享存储。显式 FP32 解码与投影可改选按输出行分块的 Q8_0 kernel，接受不齐块的输出维。

```python
import numpy as np
from compiler.v02 import Builder, Compiler, execute_cpu

b = Builder()
x = b.input("x", ("T", 4))
w = b.constant("w", np.ones(4, dtype=np.float32))
y = b.emit("rms_norm", x, w, eps=1e-6)
bindings = {"x": np.arange(12, dtype=np.float32).reshape(3, 4)}
plan = Compiler().compile(b.finish(y), bindings)
result = execute_cpu(plan, bindings)
```

可在构图中指定任意已有 SSA 输出，或在编译时用 `expose` 临时保留值。融合包括 RMSNorm + 行量化、Q8_0 反量化 + 投影、同输入 QKV、RoPE + KV 追加、因果掩码 + softmax、SiLU + 乘法、残差加法 + RMSNorm。中间值有外部观察者或多使用者时保持其独立定义。QKV 合并调度命令，共用一次域提交，NumPy 内仍各自做三个投影。算子注册接收推导和同步实现并声明 `cpu` 或 `mock` 路由。

`MockExecutor` 复用调度器 `OwnerLanes` 和 `MockLane`。规划比较 PD0、PD1 及按连续切点分别交换两端的方案，按照各域保留、按 64 B 对齐的常量驻留和张量槽预算准入。跨域跳转逐块经宿主中转。计划计算冷/热 H2D、D2H、转移长度、理论通信成本和各域峰值。Executor 实测计数并校对计划。CPU 回退需要显式启用。当前执行为顺序 DAG 命令，支持任意 DAG 数据依赖及单切点布局，端到端属于 CPU 与 CPU-backed Mock 证据。`slot_bytes` 计入预留张量槽，NumPy 和 BLAS 内部临时区另属宿主执行开销。

```sh
python3 -B -m unittest examples.compiled_v02.test_compile -v
python3 -B -m examples.compiled_v02.real_block \
  --checkpoint /path/to/MiniCPM5-2B-Q8_0.gguf \
  --llama-cpu /path/to/llama-cpu-capture \
  --output /tmp/k2rt-v02-real-block
```

真实回放需要与固定哈希一致的外部 GGUF，以及模型样例中通过 CPU 捕获器生成的冻结请求。测试记录 28 token 前填和随后单 token 解码，后者复用前填实际 K/V。CPU 差分使用逐节点 FP64 计算及独立 llama.cpp 抽样。源树上 `examples/model_v02/` 使用同一个编译器执行完整模型。
