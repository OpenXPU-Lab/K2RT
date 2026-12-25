# 整数矩阵算子

## MatMulInteger

`matmul_integer.h` 接收紧密行主序的 A[M,K]、B[K,N]，输出 Y[M,N] 为 int32。每个输入分别支持 int8 或 uint8 及同类型标量零点。先检查完整输入的字节数、类型、零点和中心化范围。K 为 1–64，M 逐行、N 每次最多 32 列，余维补零。超出 [-128,127] 的中心化结果会在首个设备调用前被拒绝。每个输出的整数绝对值上界为 64 × 128 × 128。

每个 tile 复用同一双投影图。第一段权重为 16I、右移 4，所有有符号字节都能精确复原。第二段按输出行保存转置后的 B，产生 32 个 int32 结果。宿主执行零点平移、重排、补零和结果裁剪。点积由 KL1 两阶段执行。每次调用独立建立图、传输和审计。设备错误后停止，completed 返回已完成的图数，调用者应丢弃未完成请求的部分输出。

在仓库根目录运行 `bash tensor/check.sh` 可用 CPU 对照实现和 UBSan 检查极值、跨列分块、错误传播及上游测试数据。测试替身 `control.c` 不得链接进设备程序。

### ONNX 原始测试件

[ONNX 1.19.1 MatMulInteger 参考](https://github.com/onnx/onnx/blob/v1.19.1/onnx/backend/test/case/node/matmulinteger.py) 的原始模型和 5 个 TensorProto 位于 `onnx/`，来源为 PyPI 的 ONNX 1.19.1 CPython 3.10 manylinux x86-64 wheel，许可证见 [LICENSE](onnx/LICENSE)。`python tensor/extract_onnx.py /path/to/onnx-1.19.1-….whl` 核对 wheel SHA、解析固定形状和 dtype、提取未经改动的测试件，以独立整数计算校验结果后生成 fixture.h。

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 \
   tensor/matmul_integer.c tensor/onnx_case.c -L"$libdir" -lk2rt-kl1 \
   -Wl,-rpath,'$ORIGIN' -o "$libdir/k2rt-matmul-test"
```

设备验收由指定的设备负责人在获准窗口操作。命令参数为 `k2rt-matmul-test native|hal output.bin`。要求新的输出文件名，结果为 8 个小端 int32。每条路径调用 4 张图，分别核对上游输出。这里验证的是 ONNX 的节点语义，未实现 ONNX 通用图解析或执行提供程序。

## 归档 SDNN INT16 MAC

`mac/mac.h` 提供独立的实验性单发入口。代码来自私有硬件归档中的社区实现 `cdnn_mac_int16_pipe2.xpu`，社区许可证为 MIT，Copyright (c) 2026 Deelon。它引用的 `cdnn_ref.h` 明确注明部分辅助代码取自 XDNN。源码、SDK 与生成的私有设备镜像均由使用方另行提供，仓库只含调用桥与校验工具。

在隔离 Linux 环境、从仓库根目录执行下列步骤。输出目录需位于仓库外，并有可执行临时空间。工具链包、社区源码、辅助头、编译脚本、许可证、SDK 头和共享库都按固定 SHA 校验。

```sh
mkdir -p "$out"
bash tensor/mac/rebuild.sh "$private_hardware_archive" "$out"
bash tensor/mac/build.sh "$out" "$private_xre_root" "$runtime_library_dir"
```

两个独立编译目录产出的设备段和入口必须一致。原始设备段 4056 B，SHA-256 为 `39bbdbf87e48e8bda1f5713de1795d7078763209a1f1712759b85392f87eb63d`。构建时校验入口及镜像后生成仅供私有构建使用的头文件，尾部用零扩展至 4096 B，实际绑定前全量回读。调用桥使用 KL1 PD1、4 cluster × 8 core、32 行 tile，紧密行主序 int16 [128,64] × [64,64] → float32 [128,64]，单位尺度。输入限定 [-127,127]，拒绝低 32 位 DMA 地址回绕。SDK 函数句柄的独立析构仍未确认。

`build.sh` 分别生成真实 SDK 链接的 libk2rt-mac.so 和只在宿主运行的 mac-control。后者以控制替身核对 8192 个结果、参数顺序、代码尾部篡改、设参错误、发射歧义及显式排空。调用桥与其余入口共用 Rust 注册、保留、等待与回收逻辑。尚无本轮 MAC 真机数值或性能结果，不能用历史跑分、历史尺度或 CPU 对照替代。

### 单任务准入状态

本次未放行 SDNN MAC 真机发射。归档社区程序在数据分配前上传并注册代码，先设参再配置默认流。本桥在数据分配后注册代码，在显式流上先配置后设参。复建的 4056 B 逻辑镜像、4096 B 物理范围和 52 B 参数包仍需在同一真实 SDK 加载合同下核对。应先完成零发射的代码回读、实际地址边界和绑定检查，并明确 SDK 对参数字数的处理，之后再单独评估受控的单任务验证。当前只支持离线构建与宿主对照。
