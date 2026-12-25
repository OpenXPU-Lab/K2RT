# KL1 压缩投影编译器

[compile.py](compile.py) 用 IREE 的 MLIR Python 绑定解析并验证模块，通过 [compiler_ir.py](compiler_ir.py) 的受限前端、分块规划和 LLVM SSA 生成器，把单个量化投影编译到 KL1。输入可来自独立 MLIR，也可来自真实 GGUF 目录及 [双 PD 放置计划](../placement/README.md)。这里使用 MLIR 的通用操作表示，自定义语义由 Python 校验。尚未注册 IREE target backend，也未集成 VMFB 执行或实卡加载。

## 命令行

在 Linux 源码根目录执行。每个命令使用尚未创建的输出目录。需要 Python 3.10 以上和 IREE compiler，离线复核使用 IREE 3.12.0rc20260917、Clang 14、外部 XtDK 和 QEMU。工具链根目录包含 `xtdk` 和 `emulation`，原件身份同 [KL1 镜像构建](../../tools/kl1/build_images.sh)。

```sh
python3 compiler/packed/compile.py compiler/packed/gate.mlir "$OUT/ir"
python3 compiler/packed/compile.py compiler/packed/down_i4.mlir "$OUT/i4" --toolchain "$TOOLS"
python3 compiler/packed/compile.py "$CATALOG" "$OUT/model" --placement "$PLACEMENT" --toolchain "$TOOLS"
bash compiler/packed/check.sh "$TOOLS" "$GATE_SAMPLE" "$CATALOG" "$PLACEMENT" "$OUT/checked"
```

不传工具链时输出源模块、局部算术 LLVM 和分块计划。传入工具链后还会编译 [transport.xpu](transport.xpu) 中的搬运及工作分配代码，在其 LLVM 中按签名插入算术函数，再用 XtDK 的 XPU 后端和链接器生成目标 ELF、反汇编和 KERNEL 段。构建使用 `-ffp-contract=off`。全部命令仅访问输入文件与离线工具。验证命令使用 [已有的 32 行 PTQ 切片](../../tensor/packed/README.md)，不要把私有切片、重编码数据、工具链或固件随源分发。

## 降级合同

* [gate.mlir](gate.mlir)、[down.mlir](down.mlir) 和 [down_i4.mlir](down_i4.mlir) 给出三个独立输入。只接受一个公开函数内的 `k2rt.block_gemv` 和直接返回，验证 SSA 绑定、张量类型、属性集合与静态形状。输入为单位尺度有符号 INT8 向量，块存储为 `[N,K/128,B]` 无符号字节，逻辑输出为 N 个 FP32。N 须为 32 的正倍数，K 须为 1024 的正倍数，单个张量物理范围须小于 2 GiB。
* PTQ1_0 每组 28 B，按 16×5、8×5、2×4 生成三段解码循环，按字节乘三取高位，直接索引对应的激活。专用 INT4 每组 68 B，按低半字节优先的二补码解码，末尾两个字节必须为零。两种格式都把小端 binary16 尺度嵌在本组，偏移分别为 26 和 64。调用方逐片运行 `validate_weights`，拒绝负数、负零、非有限值及错误填充。
* 每组用 INT32 求精确点积，绝对值不超过 131072。对正零和次正规尺度按尾数乘以 2 的负 24 次方还原。点积转 FP32 后先乘再加，两步各自舍入到最近偶数。按组号顺序累计，跨块传递上一次 FP32 部分和。仅三指针搬运代码由 XtDK C++ 提供，点积、字节索引、尺度还原、浮点运算和循环均由 SSA 生成器产生。
* 规划器选取整除组数的最大八组倍数，使每核激活及权重暂存合计不超过 8192 B。权重子区的起点和终点向外取整到 64 B，局部指针跳过首部冗余。每片 32 行、每块字节数为 32 的倍数，故最后一次读到片末即止。对 17408 列每行 17 次取块，每块八组，输入 1024 B，PTQ 权重 256 B 或 INT4 权重 576 B。
* 入口 `k2rt_packed` 使用 input、weights、output 三个全局指针，4 簇 × 16 核，每簇前 8 核各负责一行。每行输出一个 64 B 缓存行，前四字节为 FP32，余下为零。按 plan.json 中的 `dispatches` 遍历，三个视图分别增加 `argument_strides_bytes` 中的步长。调用方还须提供 64 B 对齐、互不重叠且不跨低 32 位边界的有效视图、代码零尾和护栏，并按 64 B 步长收集逻辑结果。这一物理布局与先前每两行共用一个缓存行的手写内核不同。

## 模型来源与验证边界

目录入口重新计算并逐项检查放置计划。绑定记录包含文件、PD 和权重区偏移，程序按输入与输出维度分组。Bonsai 目录中的 401 个正向 Hadamard 权重分为 8 种投影形状，K 分别为 5120、6144 和 17408。逆变换词嵌入和其它算子不参与。计划没有读取整个权重文件，也没有提供 Hadamard、激活量化、真实尺度恢复、图调度或 KV 执行。该合同只计算外部已经准备好的单位尺度 INT8 与块权重的乘积。

[check.sh](check.sh) 校验 22 个非法程序、非法尺度与填充、5 个目录或计划篡改，并逐形状构建。对三种 PTQ 输入宽度和一个 INT4 入口，[verify.py](verify.py) 将同一算术 LLVM 编译为宿主函数，另将实际目标反汇编每个指令字与 ELF 中的代码核对，再调用 [已有顺序指令解释器](../../tensor/packed/replay.py)。每个入口验证 64 个核的所有 DMA、栈范围、同步及 2048 B 输出。每个入口只回放一个 32 行切片。gate 使用真实权重和确定性合成激活，其余用例为合成权重和激活。布局、共用首组尺度、逆序累加及融合乘加的负控按例记录实际改变行数。真实 gate 对后两项不敏感，17408 列合成样本另作判别。

反汇编回放采用顺序执行和 IEEE binary32 假设。这里没有运行设备、取得硬件计时、完成镜像准入或验证整层模型。所有计划保留 `launch_approved=false`。
