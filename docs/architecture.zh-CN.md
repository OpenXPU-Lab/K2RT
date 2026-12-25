# K2RT 架构

## 从计划到执行

| 环节 | 源码 | 职责 |
| --- | --- | --- |
| 应用 | [GGUF](../frameworks/ggml/model/STANDARD.md)、[Torch](../frameworks/torch)、[ONNX Runtime](../frameworks/onnxruntime) | 核验模型目录、输入顺序和输出行。GGML 与原生 Stack 各自管理 KV。 |
| 编译 | [IR](../compiler/ir)、[注册表](../compiler/REGISTRY.md)、[调度](../compiler/dispatch.py) | 描述视图和依赖，选择合格实现，计入格式转换、内存和搬运。 |
| 资源 | [Core 目录](../include/k2rt_core.h)、[内存池](../runtime/native_arena/arena.cpp)、[预留账本](../runtime/reservations/reserve.py) | 在同一份已加载运行库中协商类型化函数表，跟踪分配与协作进程的整笔预留。 |
| 执行 | [KL1 实现](../runtime/kl1/README.md)、[Stack](../runtime/kv_cache)、[驻留专家](../native/kl1/iq/resident/REBUILD.md) | 资源所有者在提交前检查形状和生命周期，完成后释放资源。 |
| 验收 | [质量工具](../quality/README.md)、[自动搜索](../search) | 绑定输出、适用范围和工件身份，替换默认实现需另外验证正确性和速度。 |

受控 Stack 请求先由 `frontend.prepare` 生成调用参数，再用待运行程序生成计划并保留原始行。
[命令绑定](../compiler/kl1_model_routes.py)核对计划和批准的包，返回命令、环境增量和凭据。
控制器持有物理卡锁时，`run_model` 复用同一绑定入口，并以现场可用页检查内存池外的预留余量。
锁、工作进程身份、库映射、运行监测、排空与退场均由外层控制器负责。完成状态未证实就保留预留。
直接调用底层 CLI 或 C ABI 不经过这套协作式启动流程。

编译时包含捕获支持才能提供 Stack 1.3 的 `run_io`，运行时双掩码为零走普通投影。
`last` 可在最后一层前馈计算时缩为一行，`full-last` 保持设备末批全宽，取最后一行隐藏态交给 CPU 输出头。
回执分列设备交付和输出头计算的行数。即便 Dense 库相同，旧版客户端仍可能不支持这一协议。

下文的历史样例沿用各自实测范围。当前构建与派发条件以对应实现指南为准。

## 驻留算子与混合图

[可执行子图](q4-resident.md)把 Portfolio 接到原生资源所有者。张量跨子图时必须保持物理表示兼容，或通过单独计价的搬运和转换步骤衔接。[低比特预算](../compiler/lowbit/capacity.py)按 PD 分开管理 HBM 与显式分配的 L3。常驻资源在所有者退出前持续计入容量。[数值验收](../compiler/lowbit/acceptance.py)分开统计模型量化、激活编码与设备计算误差。

## 按实测规划计算区域

[公共选择器](../compiler/portfolio.py) 根据算子、存储表示和精度合同匹配已有实现。[依赖调度器](../compiler/dispatch.py) 分别记录执行单元可用时间、搬运和每个资源池的预算。核心接口允许多个计算域，硬件验收限于单张 K200。调度依据和实测边界 · 整图算术合同

## 多实现与资源边界

优先保留已有实现。先核对数值合同、布局、设备身份、镜像和资源归属，再比较整图时间与容量。[矩阵规划器](../compiler/v04/auto_card.py) 在可选的行合并后对完整计划评分。社区 Q4 打包器 只交付权重数据，复用既有设备执行层。框架适配 按原 ABI 传递宿主缓冲。扩散应用 在独立进程内使用带围栏的工作区。当前自动选择限于合同相容的实现族。禁止跨所有者借用裸设备指针、自动加载未准入镜像或隐式回退 CPU。

[English](architecture.md)

K2RT 是面向第一代昆仑 K200 的可编程通用计算全栈。应用可以从逻辑整卡、带类型约束的张量算子或显式设备执行接口接入。原生入口和已支持的 IREE HAL 路径共用所有权模型。放置、精度、数据搬运与完成次序都属于执行契约。 [构建与验证](install.md)

## 驻留张量图

[图编译器](../compiler/v04/program.py) 按类型和依赖编排算子。切片延长父缓冲区的生存期。只有完整覆写、大小与保护区相同且生存期不相交的临时张量才复用槽位。常量、输出和逐算子状态独立保护。注意力输出只有一个使用者且量化与布局合同匹配时，可在本地存储直接生成 A8。

[运行时](../runtime/program.py) 按域统一放置图和工作区。同域两条流共用一个资源所有者，地址区间必须互斥。含辅助流的图只能有发射和末尾等待，提交前检查区间与空闲状态，退出前分别确认每条流。状态未确认的资源保留在原所有者下。调用者负责持有租约、提交可信编译结果和逐形状完成镜像准入。

[批次选择器](../compiler/v04/waves.py) 在已测计划中按工作区、延迟预算和尾批开销选路。网络结构由应用适配层 提供。整图实测与边界

## 前版跨引擎有序链

[公共编译器](../compiler/v04/dataflow.py) 按行分配独立任务，同一分块的投影结果、激活码、状态、逐行因子和多个消费者留在同一域。固定边执行显式移位、舍入、裁剪与重排。动态边按行选二次幂尺度，每个后继投影由 SIMD 恢复 FP32 结果。读者编码合同不一致时拒绝共享。

[运行时](../runtime/dataflow.py) 由同一 Rust 所有者管理 CL 和 SDNN，镜像登记同时核对引擎、符号、摘要、入口与参数布局。每个活动域只使用一条有序流，两域独立提交，末尾分别同步。请求仅上传初始码，回读物理输出及状态记录。验收另行读回中间张量和保护区。失败会使会话失效，关闭失败时保留租约。

该路径目前由原生规划器接入，仍需调用方提供经准入的镜像。跨域没有共享内存假设，未证明 CL 与 SDNN 同时执行，IREE 尚未自动生成这些边。失败不会切换到宿主计算。范围和复现

## 紧凑矩阵执行

[编译器](../compiler/v04/packed_graph.py)按数据类型、布局和精度合同选择 A8W8、A8W4 或 A4W4。K32 块尺度能精确折入 FP16 时可采用紧凑激活。否则自动选择已准入的 FP32 尺度镜像。两者均按原 K 顺序归约。紧凑布局在 L2 中允许相邻组的读取窗口重叠，DS 将它们重排到互不覆盖的 L1D 位置。

同一输入的兼容投影可以合并，按列分片到独立地址空间。[运行时](../runtime/packed.py)复用 Rust 缓冲区所有权，按实际预算管理 L3 与 HBM，交错提交两个域的独立计算，每域末尾同步。驻留图与主机输入输出请求使用不同的分片策略。设备租约由外层控制器管理，变更驻留域集合时使用独立工作进程。当前实测覆盖原生入口，IREE 和框架适配的支持范围单独记录。实测与限制

## 硬件与执行模型

百度在 Hot Chips 2020 展示的架构图包含两个计算单元。每单元有 4 个 XPU cluster，每个 cluster 有 16 个标量与 SIMD 核，另有 4 个 XPU-SDNN 引擎、8 GB HBM（标称 256 GB/s）及 16 MB 片上存储。该图位于 PDF 第 11 页，幻灯片页脚编号为 10。K2RT 的低层接口将两域记为 PD0 和 PD1，分配归属实际的物理域。可分配容量、片上地址边界及传输速率见各自的实测口径。 [百度 Hot Chips 2020 架构图](https://hc32.hotchips.org/assets/program/conference/day2/HotChips2020_ML_Inference_Baidu_Kunlun_v5.pdf#page=11) · K2RT 硬件证据

```mermaid
flowchart TD
    A[应用或框架适配器] --> B[张量调用或带类型的图降级]
    B --> C[原生提交或已支持的 IREE HAL 路径]
    C --> D[版本化 C ABI 与 Rust 所有者]
    D --> E[逻辑整卡放置与本域缓冲视图]
    E --> P0[PD0 流与缓冲区]
    E --> P1[PD1 流与缓冲区]
    P0 <--> T[显式张量传输]
    T <--> P1
```

## 源码入口与分工

| 层级 | 源码入口 | 职责 |
| --- | --- | --- |
| Runtime | [Rust 宿主库](../runtime/lib.rs)、[队列实现](../runtime/queue.rs)、[运行时契约](../runtime/README.md) | 持有设备分配、宿主暂存、后端上下文和流，记录已接收提交、完成不确定性和释放状态。 |
| C ABI | [基础类型](../include/k2rt.h)、[缓冲区表](../include/k2rt_buffer.h)、[发射表](../include/k2rt_dispatch.h)、[队列表](../include/k2rt_queue.h)、[张量 API](../include/k2rt_tensor.h) | 协商完整的版本化函数表，对外提供不透明的所有者句柄、有界视图和显式提交及完成操作。 |
| 编译器与执行接入 | 带类型的降级、KL1 命令生成、[原生命令契约](../compiler/v04/commands.py)、IREE HAL 接入 | 核验形状及布局，选择支持的算子，分配存储并生成有序计划。后端在发射前检查各项绑定。 |
| 原生数值 | [KL1 provider](../backends/kl1/v04/provider.h)、[整数张量算子](../tensor/matmul_integer.c)、[矩阵打包](../tensor/kl1_matrix)、[SDNN 研究内核](../tensor/kl1_raw9)、[CL 对照](../tensor/kl1_vector9) | 执行已准入的 CL 或 SDNN 内核，以及已支持的厂商库算子。打包布局、累加类型、尺度顺序、舍入与精确性逐算子定义。 |
| 存储 | [运行时 arena](../runtime/native_arena)、[provider](../backends/kl1/v04/provider.c)、[工作区规划](../compiler/v04/placement9.py)、[放置策略](../compiler/v04/policy9.py) | 分开管理设备缓冲与宿主数据，跟踪生命周期，按容量和匹配的成本样本显式准入 L3 放置。 |
| 双 PD | [整卡规划](../include/k2rt_card_plan.h)、[整卡 API](../include/k2rt_card.h)、[逻辑后端](../backends/logical)、[原生图放置](../compiler/v04/auto_card.py) | 向普通调用者呈现一张物理卡。已支持负载可以在单域执行、跨双域分片或预驻留独立副本。 |
| 传输 | [重分布 API](../include/k2rt_redistribute.h)、[集合接口](../include/k2rt_collective.h)、[传输实现](../runtime/transport)、[peer 基准](../tensor/kl1_fabric9/fabric.cpp) | 在所有者之间移动显式定界的张量区间。标准跨域复制使用宿主暂存，已获驱动证据的直连另列实测能力。 |
| 框架 | [PyTorch](../frameworks/torch)、[ONNX Runtime](../frameworks/onnxruntime)、[GGML](../frameworks/ggml)、[vLLM 实验](../frameworks/vllm)、[OpenCL C 导入](../frameworks/opencl)、[Triton 导入](../frameworks/triton) | 将已支持调用或子图映射到 K2RT，在适配层报告不支持的算子。OpenCL C 和 Triton 导入覆盖特定的提前编译内核模式。 |

## 所有权、顺序与故障

成功打开后，后端对象由绑定到原线程、物理域、设备代际和流的所有者接管。缓冲区 ID 隶属该所有者。借用的设备地址只在分配范围和允许的使用区间内有效。跨所有者或跨 PD 访问走显式传输。提交成功后取得该流的尾票据，等待当前票据确认同一批次的完成。预录原生图减少宿主调用次数，同时保留设备提交和完成边界。 [运行时契约](../runtime/README.md) · [队列 ABI](../include/k2rt_queue.h) · [KL1 provider](../backends/kl1/v04/README.md)

若后端在返回错误前可能已入队，运行时保留分配及暂存，记录已接收的前缀或末次提交的不确定状态。排空只在原所有者上确认完成。失败批次在排空后仍保持失败状态。如果完成情况未知，关闭会继续保留所有者。设备后端按准入范围核验镜像、参数布局和内存视图。 [C 所有权契约](../include/k2rt.h) · [本地设备验证](reproduce-device.md)

## 默认能力与实验证据

- **默认入口。** 源码可构建能在 CPU 上独立验证的 Rust 所有者和版本化 C 接口。逻辑整卡接口为已支持算子管理分域放置。原生 CL 绑定及显式宿主中转是现有基线。SDNN 绑定和高级放置实验须明确启用并通过相应准入。设备构建由使用方提供匹配的 SDK。 [安装说明](install.md) · [KL1 provider 契约](../backends/kl1/v04/README.md) · [第三方通知](../THIRD_PARTY_NOTICES.md)
- **测量范围。** 带保护区的实测覆盖本域 CL 与 SDNN 运算、本域 HBM 与 L3 访问、各 HBM/L3 端点组合的对等传输、双域工作量及限定的工作区分配。改变数值契约的归约和失败的 CL 预取候选也纳入报告。结论以实际运行的配置、算子与负载为界。 硬件报告 · 性能报告与复算

## 相关实现

Paddle Lite 的昆仑 XTCL 接入文档列出 K100 和 K200，配置目标为 `xpu1`。其 NNAdapter 适配器通过原厂图 API 构建支持的子图。文档列出的完整示例清单在 R200 上验证，一代设备覆盖其中部分模型。这是比较算子支持和数据搬运边界的原厂图接入参照。 [Paddle Lite XTCL 指南](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/docs/demo_guides/kunlunxin_xtcl.md) · [NNAdapter XTCL 引擎](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/nnadapter/nnadapter/src/driver/kunlunxin_xtcl/engine.cc)

`kunlunK200_lib` 公开了独立的 C++ 设备库、原生内核和 KL1 基准。K2RT 的 SDNN 研究记录将其 Q4 布局和 N32 流水列为设计参考。K2RT 自身的执行契约由 Rust 所有权、带类型的降级、C ABI 和显式双 PD 放置组成。 [kunlunK200_lib](https://github.com/UnagiDojyou/kunlunK200_lib) · [K2RT SDNN 研究记录](../tensor/kl1_mac8/README.md)
