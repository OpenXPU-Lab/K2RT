# GGML 的 K2RT0 加速器

完整 GGUF 模型由[标准前端](model/STANDARD.md)按调用方选择接入上游 GGML、[K2RT 投影桥](kl1/README.md)或[直接 Stack](model/README.md)。下文的 FP32 张量插件保留原有接口，适用于独立子图。

这是 GGML 0.28.0 后端接口 v3 的动态插件。调用方通过 `ggml_backend_load` 加载插件，取唯一设备 `ggml_backend_reg_dev_get(reg, 0)`，用 `ggml_backend_dev_init(device, nullptr)` 选择整卡。输入和结果是 GGML 的连续宿主张量。K2RT 在图执行期间持有设备缓冲，节点间可直接消费前驱输出。单节点失败不会降级为 CPU；若使用外部 GGML 调度器，调度器仍可把不支持的分区放到其他后端。需要严格设备运算时，调用方应直接提交完整支持的子图并检查 `ggml_backend_graph_compute` 的返回值。

默认发布全部 GGML 节点的宿主结果。直接提交完整图时，参数 `"sinks"` 仅发布没有消费者的节点以及标为 GGML_TENSOR_FLAG_OUTPUT 的结果。在分区边界显式标出需要读回的中间节点。两种模式都在图完成后统一读回，失败时不向 GGML 发布部分结果。跨次调用不缓存权重。单次图上限 64 节点，输入、权重和中间量须同时装得进逻辑设备当前的池。当前默认每域 64 MiB。只接受连续 FP32 一、二维张量，暂不接收 view、原地写或跨批广播。

| GGML 算子 | K2RT 处理 |
| --- | --- |
| MUL_MAT | [K,N] 与 [K,M] 的连续行主序字节对应 LINEAR。跟随 X 的实际域放置权重，分片时复制所需整权重 |
| ADD、MUL | 等形逐元素，ADD 还可接一行偏置 |
| SUM_ROWS | 归约内层维度 |
| UNARY | ReLU 和 SiLU |

## 构建和测试

以已核对的 ggml 源码树和同一运行时版本的 tensor 库构建，无需更改上游源码。以下前两行只构建，后两项测试须使用离线 mock，或由窗口负责人在批准硬件上执行。测试所选运行时目录须同时包含 `libk2rt_tensor.so`、`libk2rt.so` 和 `k2rt-tensor-worker`。程序和插件应使用同一套 GGML 核心共享库。硬件版另需 XRE、XDNN 库路径。

```bash
bash frameworks/ggml/build.sh "$GGML_SRC" "$RUNTIME" "$OUT"
export LD_LIBRARY_PATH="$OUT/bin:$RUNTIME:$LD_LIBRARY_PATH"
"$OUT/bin/ggml-k2rt-check" "$OUT/bin/libggml-k2rt.so"
"$OUT/bin/ggml-k2rt-check" "$OUT/bin/libggml-k2rt.so" "$MINICPM_GGUF"
```

第一项运行两次 128×128 输入和 256×128 权重的线性层、行偏置、ReLU、行求和。两次分别使用原输入和取负输入，以 CPU 双精度逐元素复核。第二项读取 MiniCPM5-2B-Q8_0 的八个真实 embedding 行和首层 K 投影 256×2048，使用 GGML 的 Q8_0 反量化在宿主生成 FP32 夹具。参考与设备使用同一组展开数据。这个测试不包含 RoPE、attention、KV 等完整模型流程，不代表 W8A16 精度或 GGUF 量化设备计算。直接提交 Q8_0 MUL_MAT 和包含 SQRT 的图会被拒绝。预算、同步和 H2D/D2H 收据由同一个 tensor 所有者返回。

## 标准 GGML 调度器的混合计算

另一个样例启用同源 GGML CPU 后端。把 K2RT 和 CPU 按优先顺序交给 `ggml_backend_sched_new`，让调度器选择每个节点，无需逐节点指定设备。使用默认输出模式，使调度器可以读取分区边界。权重和偏置通过 GGML 的 WEIGHTS 缓冲区跨请求保存。调度器分配的临时输入允许在最后一次使用后复用，调用方应在每一轮重新填入激活。

```bash
cmake -S frameworks/ggml/scheduler -B "$OUT/schedule" -DGGML_SRC="$GGML_SRC" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/schedule" --target ggml-schedule -j3
LD_LIBRARY_PATH="$RUNTIME:$OUT/schedule/upstream/src" \
  "$OUT/schedule/ggml-schedule" "$OUT/bin/libggml-k2rt.so"
```

这项独立测试要求每轮有三个分区。线性层、加偏置和 ReLU 由 K2RT 执行，平方根由 CPU 执行，逐行求和返回 K2RT。按调度器报告的后端逐一核实，再检查实际 K2RT 图数和节点数，最后用独立参考比较两轮不同输入的结果。离线测试将 RUNTIME 指向模拟环境。实卡环境需按同一批准流程另测。
