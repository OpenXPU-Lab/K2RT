# K2RT

[English](README.md)

[MAIN46 分组前填、KL1 原生权重布局与 GDN 设备组件](examples/main46/README.zh-CN.md)

[MAIN45 Linux 推理、双域 Q6_K 输出头、Fold43E 与 HC_POST](examples/main45/README.zh-CN.md)

[MAIN43 专家常驻与 Linux 部署实测](examples/main43/README.zh-CN.md)

[MAIN42 Linux 本机推理与验收](examples/main42/README.zh-CN.md)

K2RT 是面向昆仑 KL1 加速器的通用计算平台。应用面向一张逻辑 K200 整卡提交任务，同一项计算可以有多种实现。编译器规划张量放在哪里、算子怎样执行，Rust 运行时负责管理内存和设备程序，直到使用它们的任务完成。 · [MAIN41 同机部署与实测](examples/main41/README.zh-CN.md)

[源码候选版 v0.8.0-rc.1](https://github.com/OpenXPU-Lab/K2RT/releases/tag/v0.8.0-rc.1) · [架构](docs/architecture.zh-CN.md) · [示例](examples) · [实测与研究](docs/research/README.md)

## 从 GGUF 生成文本

[整模型运行入口](examples/gguf38/README.zh-CN.md)复用社区 llama.cpp 的计算图，已在 K200 的 PD0 上运行 TinyLlama 1.1B Chat 与 Llama 2 7B Base Q4_0。K2RT 在原有设备资源上选择 Q4 矩阵实现、复用常驻权重并核对设备 KV 写入。[实测对照](docs/research/gguf38.md)分别列出生成耗时、算子位置和仍由宿主完成的工作。

## 主线新增低比特计算与混合图执行

[混合图规划器](docs/q4-resident.md)可以绑定紧凑 Q4_0 门控 MLP、XDNN W8A16 会话、M28 / M1 投影及原生注意力。规划器按张量的实际位置和精度衔接算子，把常驻权重、KV 页、工作区和显式传输纳入预算。[GGUF 格式描述](compiler/lowbit/README.md)覆盖七种格式，IQ3 与 IQ2 本轮仅提供描述和容量规划。

[设备端点接口](docs/device-endpoints.zh-CN.md)允许同步计算区域交接有效张量，或选择单独定价的显式搬运。Host 规划器区分 M=1、4、8、16、32。当前 Q4_0 执行器限定单域 M1、H3584、I18944。W4-Gg 使用独立的派生面板描述，未注册设备实现。

用 Qwen2.5-7B-Instruct 第 0 层的真实权重和一行激活分别测试两域，组合后的 Q4_0 MLP 从图提交到末等耗时 **3.711 / 3.707 ms**，权重常驻时完整主机请求为 **4.673 / 4.684 ms**。另一次验收由 Portfolio 选择唯一合格的 MLP 实现，原生残差算子直接读取同一 owner 的 HBM 输出。该结果限于一个子图，尚未比较多个等价候选。[实测口径与复现](docs/mlp37.zh-CN.md) · [构建要求](docs/q4-resident.md#build-and-admission)

## 一张整卡，两个存储域

每个物理域（PD）有独立的队列、地址范围和内存预算。一次分配归属一个 PD，可切分的张量则能利用两个域的空间。[整卡规划器](runtime/card)分别记录单次连续分配的上限和分片可用的总容量。

对于读取同一激活的多组投影，[矩阵规划器](compiler/v04/auto_card.py)可以合并兼容的乘积，按输出列分给两个 PD。规划时会权衡复制输入、汇集输出的成本和并行计算的收益。对于独立请求，还可以让每个 PD 各运行一份模型副本，分别持有权重与临时空间。

```mermaid
flowchart TD
  A[框架适配器或应用] --> B[带类型的计算图与数值约定]
  B --> C[编译器与调度器]
  P[Provider 提供的实现和实测代价] --> C
  C --> R[Rust 运行时与版本化 C 接口]
  R --> D0[PD0 · 域内 HBM 与 L3]
  R --> D1[PD1 · 域内 HBM 与 L3]
  D0 <-->|显式复制与完成确认| D1
```

## 在主机上运行整卡规划示例

在 Linux x86-64 上准备 Rust 与 Cargo 1.85.1 和 C11 编译器。在仓库根目录构建 `libk2rt.so` 并链接 [C 语言规划示例](runtime/card_caller.c)。示例使用两份模拟的物理域描述，在 CPU 上完成。

```sh
cargo build --release --locked --offline
cc -std=c11 -Iinclude runtime/card_caller.c -Ltarget/release \
  -Wl,-rpath,"$PWD/target/release" -lk2rt -o target/card-plan
./target/card-plan
```

看到 `PASS card topology` 即表示示例通过。程序通过[整卡接口](include/k2rt_card_plan.h)依次调用 `discover`、`plan` 和 `validate`，确认 1024 × 4096 × 4096 矩阵乘被切为两片，再更新设备代际，检查旧计划是否失效。两片输出共需汇集 16 MiB。编写自己的调用程序时，用 `k2rt_card_planner_v1` 取得函数表，填入当前会话的物理域描述。

完整的主机验证还需要 AVX/F16C、C++17、Bash、CPython 3.10–3.12 与 NumPy。按[安装指南](docs/install.md)配置后，运行 `bash tools/verify_public.sh` 和 `python3 -IB tools/replay_public.py --self-test`。

## 主线如何执行计算图

**编译器与统一规划器。** [编译器](compiler/v04/program.py)描述带类型的操作、张量视图与依赖关系。[Portfolio 注册表](compiler/portfolio.py)可为同一段图提供多种实现，先按形状、布局、精度和目标设备筛选。[调度器](compiler/dispatch.py)再计入准备、格式转换、传输和存活内存的成本。即使内核本身更快，昂贵的输出转换也可能让另一种方案更合适。

**Provider 与原生数学库。** [Provider](compiler/admission.py)将可支持的算子绑定到具体实现及其执行条件。可选实现包括[原生内核](tensor)、XDNN 算子以及复用已有打包权重的适配器。在[打包矩阵路径](examples/packed/README.md)中，多个乘积能复用一次激活编码，各自保留权重编码和尺度。归约顺序与尺度精度也是选择条件。

**运行时与存储。** [Rust 运行时](runtime/lib.rs)通过[版本化 C 函数表](include/k2rt.h)提供资源和队列接口。张量视图会延长底层分配的生命周期。在支持的路径中，权重可驻留 HBM，规划器可把临时分块放入显式管理的 L3。[传输层](runtime/transport)跟踪跨域复制，使用方在复制完成后读取副本，最后一个读者完成后临时空间才能复用。

**框架接入。** 使用 [PyTorch PrivateUse1](frameworks/torch/README.md) 接入原生张量存储，用 [ONNX Runtime 自定义算子](frameworks/onnxruntime/README.md)执行两次量化投影，或通过 [GGML 后端](frameworks/ggml/README.md)提交支持的子图。各示例给出了框架与设备之间交换的张量格式。

## 在 K200 上运行

准备兼容的原厂 Linux 驱动和 XRE。[SDK 检查](docs/reproduce-device.md)还会使用 XDNN。设置 `XRE` 和 `XDNN` 指向组件目录，将 `DEVICE` 设为已预留的空闲 XRE 设备序号。第一条命令仅编译链接，第二条命令提交 32 × 4096 的 FP32 逐行归约，核对输出、保护区与资源释放。

```sh
python3 -IB tools/reproduce_device.py --build-only --xre "$XRE" --xdnn "$XDNN"
python3 -IB tools/reproduce_device.py --run --device "$DEVICE" --xre "$XRE" --xdnn "$XDNN"
```

运行原生程序时，构建 [KL1 Provider](backends/kl1/v04/README.md)，再按[数据流示例](examples/dataflow/README.md)加载针对目标设备核验过的程序。[OpenXPU-Lab 驱动补丁](https://github.com/OpenXPU-Lab/kunlun-kl1-driver)为特定同卡 SSE-DMA 实验提供可选扩展。

## 应用与版本

**[v0.8.0-rc.1](CHANGELOG.md) · 独立图像请求。** 源码候选版包含主机运行时、整卡规划、原生数学库与应用示例。在 [SD1.5 双副本示例](examples/sd15/replicas/README.md)中，两个 PD 各运行一个请求，生成两张 512 × 512 图像用时 **26.06 s**，PD0 串行用时 **46.82 s**。两组均采用 20 步 Euler。这次[配对实测](docs/research/sd15-full13.md)从启动计至最后一张 PNG 生成，每个请求使用新启动的 Python 进程。两种调度生成的图像均与对应种子的参考图像一致。

**主线 · 驻留的 Transformer 请求。** 统一规划器和 [Provider 注册机制](docs/research/provider-intake.md)在主线持续开发。[42 层 Q8_0 对比](docs/research/graph21.md)中，紧凑投影与分拆编码将输入 A 的请求中位耗时从 **837.66 降至 760.80 ms**。每种路径运行三次，包含 28 个输入标记和五步解码，计时排除启动与权重上传。FP32 logits 与设备对照逐位一致。

**研究候选。** [分页注意力](docs/research/attention20.md)和[严格直传](docs/research/flow16.md)分别有独立实验和运行条件。[研究指南](docs/research/README.md)按工作负载、存储放置和运算方式整理实测结果。

[贡献指南](CONTRIBUTING.md) · [OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md)
