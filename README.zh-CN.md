# K2RT

[English](README.md) · [架构](docs/architecture.zh-CN.md) · [安装](docs/install.md) · [模型运行指南](frameworks/ggml/model/STANDARD.md) · [数值验收](quality/README.md)

K2RT 是面向昆仑 KL1 加速器的通用计算运行时与编译器。编译器规划张量位置和整卡调度，Rust 运行时管理分配与队列，通过 [C 接口](include/k2rt_core.h)交付资源，并记录何时可以复用。

**源码分发范围**　公开树提供宿主测试和可复算的汇总。设备执行还需配套驱动、外部库和已核准的设备程序。模型文件、私有调度权限和专有二进制由部署方提供。

## 选择入口

| 任务 | 源码与文档 | 适用范围 |
| --- | --- | --- |
| 通用张量图 | [编译器 IR](compiler/ir)、[注册表](compiler/REGISTRY.md)、[Rust 运行时](runtime) | 张量视图、放置、依赖顺序和资源归属 |
| 框架接入 | [PyTorch](frameworks/torch/README.md)、[ONNX Runtime](frameworks/onnxruntime/README.md)、[GGML](frameworks/ggml/README.md) | 各适配器分别列出支持的计算 |
| 加载 GGUF 模型 | [模型前端](frameworks/ggml/model/STANDARD.md) | 选择 GGML 计算图或满足条件的 K2RT Stack 程序 |
| Qwen4 分体模型 | [Strata](runtime/strata/README.md)、[驻留专家构建](native/kl1/iq/resident/REBUILD.md) | 外部引擎，主权重与 PLE 分别校验，逐层核格式和支持范围 |
| 评估改动 | [数值验收](quality/README.md)、[算子证据](runtime/kl1/README.md)、[自动搜索](search) | 在相同工件、输入和精度约定下比较，验收后才能替换默认实现 |

## 哪些计算已经上卡

K200 PD0 已运行 MiniCPM5-2B 的 42 层和 TinyLlama 的 22 层 Transformer，包括 Q4_0 投影、注意力和 KV 更新。嵌入查表和 GGML Q6_K 输出头由 CPU 执行。Stack 1.3 短版实测到 512 个位置，[长版](runtime/kl1/README.md#long-prefill)实测到 1,024 个位置。在各自相同的固定前缀上，按 128 或 129 行分批得到的完整隐藏态和全词表分数摘要一致。逐行对照纯 CPU GGML 时，每行分数都有差异。

在仓库根目录可直接复核公开汇总。

```sh
python3 -IB quality/check.py mini-summary
python3 -IB quality/check.py wide-summary
python3 -IB quality/check.py triad --published quality/k2rt_quality/wiki-triad.json 8d2d1ea802cc881af9c53acad133618d0ad473a99f45a79ff8e6378b3ad63d94
python3 -IB quality/check.py mini-summary --stack quality/k2rt_quality/mini-stack.json 8621c3c7419bb35204723f81097b7e714fdc448e474b013fc53850bab5e47881
```

前两条复核 Mini 的 CPU 量化对照和两个模型的固定前缀。第三条复核[三个模型的 WikiText-2 汇总](quality/README.md#三模型-wikitext-2-实测)。MiniCPM5-2B、TinyLlama 和 Llama 2-7B 合计 1,874 块，修复后的社区版与 K2RT 桥接版 GGML 逐块分数相同。

最后一条独立复核 MiniCPM5-2B Q4_0 的全部 559 块。CPU 一次输入 512 行，PPL 为 16.58559。K200 原生 Stack 每块分四次输入 128 行，PPL 为 16.57725。Stack 猜中 142,545 个目标中的 64,773 个。此项统计衡量对语料的预测，不提供两后端的逐词同选率。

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

排查宿主问题时，运行 `python3 -IB tools/reproduce_device.py --self-test` 检查参考结果和错误处理。在 Git 检出目录中，按[安装指南](docs/install.md)配置工具链后运行 `bash tools/kl1/test_source_kit.sh`。

## 在 K200 上运行

准备兼容的原厂 Linux 驱动和 XRE。[SDK 检查](docs/reproduce-device.md)还会使用 XDNN。设置 `XRE` 和 `XDNN` 指向组件目录，将 `DEVICE` 设为已预留的空闲 XRE 设备序号。第一条命令仅编译链接，第二条命令提交 32 × 4096 的 FP32 逐行归约，核对输出、保护区与资源释放。

```sh
python3 -IB tools/reproduce_device.py --build-only --xre "$XRE" --xdnn "$XDNN"
python3 -IB tools/reproduce_device.py --run --device "$DEVICE" --xre "$XRE" --xdnn "$XDNN"
```

运行原生程序时，构建 [KL1 Provider](backends/kl1/v04/README.md)，再加载针对目标设备核验过的程序。[OpenXPU-Lab 驱动补丁](https://github.com/OpenXPU-Lab/kunlun-kl1-driver)为特定同卡 SSE-DMA 实验提供可选扩展。

[贡献指南](CONTRIBUTING.md) · [OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md)
