# 离线模型子图示例

从 K2RT 源码根运行以下命令。每次给出新的空输出目录。

```sh
python -B examples/subgraphs/chain_demo.py --out ../evidence/compiler/chain-replay
```

主示例复用 8 条冻结数字分类输入。通用 SSA 自动生成两条命令。适配器绑定 4,160 B 的第一阶段压缩权重和量化移位参数、2,048 B 的第二阶段权重，调度器选择放置，每个 mock 域只访问自己的有界地址空间。一个宿主 FIFO 批次提交冷、热两个请求，调用者只等一次尾票据。

| CPU mock 场景 | 自动放置 | 冷／热权重上传 | 峰值 | 中途搬运和释放 |
| --- | --- | --- | --- | --- |
| 每域 5,632 B | PD0 → PD1 | 4,160 / 2,048 B，热轮两域均为 0 | 5,184 / 3,584 B | 每轮中间 512 B，经 192 + 192 + 128 B 的双腿宿主中转。每域关闭时均累计释放 5 个缓冲。 |
| 每域 8,192 B | PD0 → PD0 | PD0 6,208 B，热轮为 0 | PD0 7,744 B | 两轮无中转，关闭时 PD0 累计释放 8 个缓冲。 |

四份 1,024 B 输出都与冻结分类器参考逐字节相同。摘要保留容量计划、分域传输与释放、FIFO 票据，以及生产和消费端对中间字节的相同 SHA-256。

## 数值回放

```sh
python -B examples/subgraphs/test_graph.py
python -B examples/subgraphs/run.py --out ../evidence/compiler/run-native
python -B examples/subgraphs/offline.py ../evidence/compiler/run-iree
python -B examples/subgraphs/offline.py ../evidence/compiler/run-owner --with-owner
```

前两条只需 Python 标准库。默认运行 `digits` 和 `layout`。如需复算 `q25` 和 `q3`，使用 `run.py --model-rows /path/to/model-rows` 提供两组固定输入。第三条使用预先缓存的 IREE CPU 工具链镜像。第四条使用 `K2RT_RUST_CACHE` 和 `K2RT_CARGO_CACHE` 指定 Rust 1.85.1 和 Cargo 缓存，并从当前源码构建宿主 owner。Docker 包装器关闭网络，挂载只读源码、可选只读编译缓存及指定证据目录。CPU 模拟共享既有 Rust queue ABI，未装载厂商驱动或设备运行库。

| 用例 | 输入、图和独立参考 |
| --- | --- |
| `digits` | 复用已训练数字分类器的 8 条冻结实际图像及完整两层权重。两次 I8 点积之间做独立的 per-channel 右移量化。比较冻结的 256 个 I32 输出和 512 个 I8 中间字节。 |
| `q25` | Qwen2.5-7B W8A8 第 0 层 `q_proj` 的第 0 个输出通道，完整 K=3584，实际 I8 权重、BF16 尺度和偏置。两个确定性 BF16 激活及一个零行先动态量化，再做 I32 点积和含 FMA 的 BF16 反量化。 |
| `q3` | Qwen3-1.7B W8A8 第 0 层 `q_proj` 的第 0 个输出通道，完整 K=2048。复用同一 lowering，图没有偏置输入。 |
| `layout` | 秩 3 的 FP32 非连续视图和秩 2 行广播，加法接 ReLU。期望值直接由输入下标公式生成。 |

Qwen 参考以独立构造的确定性 I8 token 点积为起点，按固定 FP32 次序计算最终 BF16。单行原始权重及 Safetensors 头、偏移、范围和分片标识通过既有 `tensor/w8a8/review_model_rows.py` 校验。模型样例仅覆盖归档行，模型的注意力、剩余投影、推理与服务另行验收。两个权重来源的模型卡都标注 Apache-2.0，原始资料仅复制用于该离线取样的行与头。[Qwen2.5 来源](https://huggingface.co/RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8/tree/ef9e1cca359fbad39c343f337023317444a5fe8a) · [Qwen3 来源](https://huggingface.co/ishita-codes-ai/Qwen3-1.7B-W8A8-INT8/tree/d05640e680ca0f0f0acdc3564cf998e8c15cc466) · [Apache-2.0 文本](../third_party/LICENSE) · [Digits 资料](../digits/README.md)

`summary.json` 汇总所有请求的入口和原始文件的 SHA-256。每例目录有 `plan.json`、`native.json`、`native-unfused.json`、来源记录及原始输入、输出、参考字节。IREE 路径另保留 linalg、Stream、VMFB、编译日志与 `iree.json`。该路径还执行既有数字分类 bridge 的 11 个计划变异拒绝检查。主动选择 owner 模拟时，`fixed-digits/owner.json` 额外记录八行分别走现有 Rust owner 的票据与宿主回调计数。通用图的工作量全部执行在 CPU，设备工作量和传输量为零，未知 IREE HAL 运行计数用 `null` 保存。计划和模拟计数用于语义、容量及传输口径核对。

## 注意力与 RMSNorm

下面的命令默认执行合成 softmax 和掩码对照。若自行持有匹配哈希的捕获件，可设置 `K2RT_SUBGRAPH_FIXTURES` 指向含 `attention` 和 `rms` 子目录的输入根。

```sh
python -B examples/subgraphs/norms.py --out ../evidence/compiler/norms-native-replay
python -B examples/subgraphs/offline.py ../evidence/compiler/norms-iree-replay --norms
```

- MiniCPM5-2B-Q8_0 的真实第 0 层解码位置 28 取 16 头 × 256 项 QK 输入，29 个有效位置每头共享同一掩码。图接收错位的跨步秩 4 视图，转置后执行 FP32 scale 和 masked softmax。对比 FP64 独立参考和历史同批 FP32 softmax 原件。
- MiniCPM5-2B 的真实第 0 层 O projection、残差和 gamma 原始 FP16 展开到 FP32，以秩 3 输入执行残差相加接 RMSNorm。独立 FP64 参考按通用 FP32 算子合同检查。历史 FP16 原件含中间残差舍入，单独运行既有原件复算，要求两个 2,048 字结果逐位相同，再记录通用输出与该历史合同的误差。
- 额外执行秩 2 大幅度与全掩码对照，以及秩 3 无掩码对照。回归拒绝错误掩码尺寸、非二值掩码及非正 epsilon。移位、指数和归约属浮点容差验收，掩码位置额外逐字节要求正零。
