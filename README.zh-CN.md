# K2RT

**OpenXPU-Lab 面向第一代昆仑芯 KL1 的通用计算软件栈。**

[English](README.md) · [总体架构](docs/architecture.zh-CN.md) · [安装](docs/install.md) · [硬件矩阵](docs/research/hardware.md) · [实测性能](docs/research/performance.md) · [版本记录](CHANGELOG.md)

K2RT 给框架提供一张逻辑 K200 卡。对已经支持的算子，上层提交完整张量、布局和精度要求，运行时负责在两个物理域中分配、分片、调度、传输和汇合。两个域仍拥有独立的地址空间。程序可以使用原生命令或已接通的 IREE HAL 路径，未支持的请求需显式报错。

**v0.8.0-rc.1 是源码候选版。** 宿主库可以独立构建。设备运行需要匹配的 Linux 驱动、相应原厂组件和通过准入的设备程序。当前硬件验证限于一张 K200，其他 KL1 型号尚待独立验证。

## 主分支的整图规划

[KL1 整图实测](docs/research/graph20.md)覆盖共享 W8 权重、多行矩阵、分组单行计算、并行编码和双域放置。在 28 个输入位置及后续 5 步解码的驻留请求中，中位耗时从 3.121 秒降至 0.829 秒，完整 FP32 词表逐位一致。[分页注意力](docs/research/attention20.md)按独立合同验证。这些结果限于主分支已测组合。

[单域 XDNN W8A16](docs/research/w8-portfolio22.md) 已接入统一规划器的实测回放。两个域分别实测，旧路径仍在单请求上领先。混合执行器尚待整图实机验收。

[紧凑多行投影与分段编码](docs/research/graph21.md)在新一轮同窗对照中，将两份短输入的驻留请求中位耗时分别从 838 降至 761 毫秒、从 701 降至 631 毫秒。该路线需显式启用。

[计算实现准入](docs/research/provider-intake.md) 把已审镜像、形状和域实测绑定到算子区域。[共享 W8 权重](docs/research/shared17.md) 让对照图的采样显存峰值从 5.094 GB 降到 2.704 GB，输出逐位一致。另一个三位前填合同将驻留请求中位时间从 4.149 秒降至 3.087 秒。更快的双位前填和一组 [PyTorch 常驻配置](compiler/platform/README.md) 未通过独立数值验收。

[图调度器](docs/research/dispatch16.md) 根据实测成本、各域独立容量和依赖关系分配工作。八输出 Q4/Q8 驻留图通过调整放置和复用激活，从 4.963 ms 降至 3.072 ms。[完整请求规划器](docs/research/portfolio-compare.md) 在调用方允许的算术合同内选择实现。[Stream16](tensor/kl1_stream16/README.md) 保留 K32 分块尺度并共享激活编码。[严格 Direct 实验](docs/research/flow16.md) 在图边界核验传输完成。上述路径均须匹配校准和准入条件，当前按需启用。

## 前期计算后端实测

[双行激活与 K32 分片](docs/research/paired15.md)在 42 层负载中接管了每步全部 254 个单行投影。相比原有序 Q8 路径，贪心解码从 1.40 升至 2.83 tok/s。该方案占用更多显存，浮点结果有变化，吞吐仍低于九项折叠路径。

[紧凑块尺度投影](docs/research/block15.md)和[逐次确认的 Direct SSE](docs/research/direct15.md)已接入双域整图。两项均保留显式选择，本次减少权重占用、缩短单次传输等待后，完整请求仍未加速。[双层 FlashAttention 图](docs/research/flash15.md)单独验证了设备驻留与双行激活编码。[vLLM 对照](docs/research/vllm15.md)记录了实际工作线程释放资源及并发输出差异。

[双域整图对照](docs/research/provider14.md) 覆盖八角色流水、按实测选路和分块对角计算。在一张 K200 上，原生 MAC 可以接管每步解码的 256 次矩阵乘积，末行完整词表与对照逐位相同。42 层网络在权重驻留、输入 28 个 token、生成 6 个 token 的条件下，请求中位时长从 656.65 降至 617.52 毫秒。预填仍走原厂矩阵库。新路径需要显式启用，仍沿用三平面权重表示。

[W53 接管版](docs/research/sd14.md) 从启动到 PNG 的中位数为 12.05 秒，20 步中间结果与历史路径逐字节一致，耗时落在历史对照范围内。[vLLM 同条件对照](docs/research/vllm14.md) 保留原有 CPU 前端，将全连接和融合 MLP 交给 K2RT。八并发吞吐仍略低于旧 ABI。

- [社区 Q4 设备程序](docs/research/q414.md) 和 [FlashAttention 驻留链](docs/research/flash14.md) 的验证范围限定在子图。
- [Direct SSE 传输](docs/research/sse14.md) 使用临时试验驱动，原模块已恢复。整图默认通信路径未变。

## v0.8 完整应用基线

[矩阵编译器](compiler/v04/wide.py) 将三个激活平面合并为一次原厂矩阵调用，保留原有归约顺序与资源所有权。2B Transformer 在权重驻留、输入 28 个 ID、生成 6 个 ID 的条件下，请求耗时从 **747 ms 降至 628 ms**，各步末行完整词表逐位一致。解码仍约 15 tok/s。[调度、精度与填充对照](docs/research/scale13.md)

[ResNet-50](examples/vision13/README.md) 将 JPEG 预处理与设备执行重叠，吞吐达到 54.7–56.1 图/秒，单图时延有所增加。[SD1.5](docs/research/sd15-full13.md) 在两个域分别执行独立请求，20 步双图共用 26.06 秒。不同应用保留各自的宿主和设备分工。

[社区原版 Q4 打包器](docs/research/math-reuse13.md)、[历史框架适配](examples/reuse13/README.md)、[分页注意力](examples/paged13/README.md)和[通信实测](docs/research/sse13-overlap.md)各自标明了准入条件、资源所有权和验证范围。

## 既有图执行能力

[计算图编译器](compiler/v04/program.py) 支持多读者、残差、紧凑投影、在线分块注意力和归约。[运行时](runtime/program.py) 按张量生存期复用存储，验证两条独立流的地址隔离，返回裁剪后的结果与显式状态。[硬件矩阵](docs/research/hardware.md) 列出已测能力与边界。

一张 K200 上，双块图像 Transformer 在等批量、等工作区的对照中，从每域单流交错的 **9,551 图/秒** 提升到每域双流的 **10,326 图/秒**。独立视觉网络双流达到 **9,660 图/秒**。这是小型训练网络从预处理后输入开始的合批吞吐。[整图延迟、内存与统计口径](docs/research/networks12.md) · [训练与实机复现](examples/networks12/README.md) · [跨域传输](docs/research/latency12.md)

## 前版设备驻留图

[原生编译器](compiler/v04/dataflow.py) 把投影结果、激活编码和逐行动态尺度留在设备上，支持跨 CL、SDNN 连续提交。[运行时](runtime/dataflow.py) 支持同一激活供多个读者使用，每个活动域只在末尾等待。[复现示例](examples/dataflow/README.md) 包含镜像准入和完整分类图。

真实 A4W4 权重投影在逐列证明精确性后，双域驻留耗时由 124.03 降到 **64.33 微秒**。[整图对照](docs/research/flow11.md) 另计输入打包、传输、同步与输出组装，单列首次准备成本。[精度门槛](docs/research/reduce11.md) · [激活复用](docs/research/fanout11.md) · [传输机制](docs/research/transport.md)

## 既有紧凑矩阵基线

[紧凑矩阵执行](examples/packed/README.md)支持多路投影复用激活、权重与块尺度常驻、跨域分片和末尾同步。编译器分别处理驻留图吞吐与带宿主输入输出的请求延迟。运行时可在一次调用内完成上传、提交、等待和回读。

在一张 K200 上，A8W4 的 M1/K2048/N4096 投影连续执行八次并在末尾同步，平均每次的样本中位数为 **125.0 微秒**。每次更换输入，从带符号行码打包到完整 FP32 输出为 **265.1 微秒**。较小的 A8W8 批次在驻留图中使用双域，在完整请求中自动选用单域。[性能和精度对照](docs/research/packed.md) · [应用验证](docs/research/application10.md) · [跨域传输](docs/research/transport.md)

## 从宿主机开始

按[离线安装说明](docs/install.md)准备支持 AVX 和 F16C 的 Linux x86-64 主机、Rust 和 Cargo 1.85.1、C11 与 C++17 编译器、Bash、CPython 3.10–3.12 和 `requirements-host.txt` 中的 NumPy。在项目根目录执行以下命令。

```sh
cargo build --release --offline --locked
bash tools/verify_public.sh
python3 -IB tools/replay_public.py --self-test
```

第一条生成 `target/release/libk2rt.so`。第二条执行 Rust 测试并动态链接四个独立 C 程序。第三条用公开计数和时间复算性能，并验证篡改样本会被拒绝。以上均可离线完成。要在卡上验证原厂 FP32 归约，请按[实机步骤](docs/reproduce-device.md)操作。原生 Kernel 另有准入要求。

## 软件栈与支持边界

| 层级 | 源码入口 | 当前范围 |
| --- | --- | --- |
| Runtime | [Rust 资源所有者](runtime/lib.rs) · [C ABI](include/k2rt.h) | 版本协商、视图边界、队列、在途资源保留及回收 |
| Compiler | [降级](compiler/v03/lower.py) · [命令](compiler/v04/commands.py) · [IREE](compiler/iree_platform) | 受支持算子的形状、布局、设备放置和命令生成，任意程序的自动编译仍未完成 |
| Native Math | [张量库](tensor) · [KL1 后端](backends/kl1/v04) | 整数矩阵、紧凑表示、归约及向量路径，显式区分累加、尺度和舍入顺序 |
| 多级存储 | [内存池](runtime/native_arena) · [放置](compiler/v04/placement9.py) | 各域独立 HBM、生命周期复用，L3 工作区仍需显式启用 |
| 双域协同 | [逻辑卡](runtime/card) · [通信](runtime/transport) | 部分矩阵和按行工作负载能自动使用两个 PD。直传须独立准入，[基于实测的通信规划](runtime/transport/fabric9.py)仍在实验 |
| 框架接入 | [适配层](frameworks) · [应用示例](examples) | PyTorch、ONNX Runtime、GGML 等覆盖选定操作，OpenCL C 和 Triton 仅支持受限导入 |

## 哪些实测改变了设计

* 每方向 128 MiB 同时传输时，三次合计带宽的中位数为 **107.53 GB/s**。PD0 向 PD1 传 4 KiB 时，驱动中转只需 **17.18 微秒**，直传却需 **602.19 微秒**。通信规划要考虑包大小、方向与端点位置。
* 双域独立执行的驻留 INT8 矩阵负载达到 **160.76 TOPS**。相同计算反复把权重从 L2 排进 L1W 时，片上重排就能成为主要开销。[性能口径与限制](docs/research/performance.md)
* SSE DMA 能跨域搬运 HBM 与 L3 数据。CL 计算核直接读另一域 L3 时发生异常。分配所有权、传输和同步依赖必须分别验证。[硬件能力与失败对照](docs/research/hardware.md)

以上数据针对限定工作负载。硬件峰值、完整模型速度和框架覆盖率均需单独验收。

## 参与开发

请先阅读[总体架构](docs/architecture.zh-CN.md)、[版本与分支规则](docs/releases.md)和[贡献说明](CONTRIBUTING.md)。公开包包含源码、可分发的测试样本和脱敏测量数据。原厂工具链、设备镜像和模型权重需另行准备。

K2RT 原创部分采用 [Apache-2.0](LICENSE)。第三方组件适用各自条款，详见[第三方声明](THIRD_PARTY_NOTICES.md)。
