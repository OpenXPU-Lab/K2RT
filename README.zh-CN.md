# K2RT

[English](README.md)

K2RT 是面向昆仑 KL1 加速器的通用计算平台。应用使用一张逻辑 K200 整卡，编译器在两个物理域（PD）之间规划工作，Rust 运行时通过版本化 C ABI 管理缓冲区、队列和任务完成。

[v0.8.0-rc.1](https://github.com/OpenXPU-Lab/K2RT/releases/tag/v0.8.0-rc.1) · [English architecture](docs/architecture.md) · [中文架构](docs/architecture.zh-CN.md) · [示例](examples) · [研究](docs/research/README.md)

## 在 CPU 主机上开始

使用支持 AVX 和 F16C 的 Linux x86-64 主机，准备 Rust 与 Cargo 1.85.1、C11 和 C++17 编译器、Bash 及 CPython 3.10–3.12。在仓库根目录构建动态库、验证 C 接口并复算公开测量。

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-host.txt
cargo build --release --offline --locked
bash tools/verify_public.sh
python3 -IB tools/replay_public.py --self-test
```

构建产物为 `target/release/libk2rt.so`。接下来可运行[数据流示例](examples/dataflow/README.md)，或按[离线安装](docs/install.md)和 [KL1 设备配置](docs/reproduce-device.md)准备环境。

## 从计算图到硬件

```mermaid
flowchart TD
  A[Frameworks and applications] --> B[Compiler and unified planner]
  B --> C[Provider selection]
  C --> D[Native math and KL1 commands]
  C --> E[Host operations]
  D --> F[Rust runtime and C ABI]
  F --> G[PD0 · HBM and L3]
  F --> H[PD1 · HBM and L3]
  G <-->|Explicit transfers| H
```

- [框架适配层](frameworks)接入 PyTorch、ONNX Runtime 与 GGML 的部分算子。[编译器](compiler/v04/commands.py)将支持的计算图转换为带类型的命令。
- [统一规划器](compiler/portfolio.py)比较候选实现的计算、准备与数据搬移成本。[Provider](compiler/admission.py)声明支持的形状、存储布局和数值约定。
- [原生数学库](tensor)提供打包矩阵乘、归约与向量运算。[KL1 后端](backends/kl1/v04)提交设备任务。
- [运行时](runtime/lib.rs)提供 [C 函数表](include/k2rt.h)。[整卡调度](runtime/card)在域内 HBM 之间分配任务，支持的路径可显式使用 L3 工作区与[跨域传输](runtime/transport)。

## 单卡应用实测

**SD1.5** 在每个 PD 各运行一个请求时，用 **26.06 s** 生成两张 512 × 512 图像，PD0 串行用时 **46.82 s**。两组均为 20 步 Euler，计时至最后一张 PNG 生成。[流程与实测](docs/research/sd15-full13.md)

**主线实验**中，紧凑投影与分拆编码将输入 A 的驻留请求中位耗时从 **837.66 降至 760.80 ms**。42 层 Q8_0 图使用 28 个输入标记和五步解码，各路径在权重上传后运行三次。[整图对比](docs/research/graph21.md)

## 参与开发

[OpenXPU-Lab](https://github.com/OpenXPU-Lab) · [KL1 驱动](https://github.com/OpenXPU-Lab/kunlun-kl1-driver) · [贡献指南](CONTRIBUTING.md) · [版本记录](CHANGELOG.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md)
