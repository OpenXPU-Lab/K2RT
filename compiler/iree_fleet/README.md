# IREE KL1 HAL 与原生 Bonsai 门投影

计算第 0 层的完整门投影，输入为单位尺度的合成 INT8 向量，权重为原 GGUF 的 17,408 × 5,120 PTQ1_0，输出为 17,408 个 FP32。覆盖一次投影，未计算完整 FFN、真实提示或整模型。当前 [原生实现](../../examples/bonsai/README.md) 和 HAL 使用同一份 1,660 B KL1 镜像、同一 Rust 库、同一显式流合同和同样的预检、回读、逐字校验。CPU 在设备打开前生成独立参考，设备输出只取自回读。

## 构建与检查

在 Linux x86-64 的源码根目录执行。需要 IREE compiler/runtime 工具 3.12.0rc20260917、Clang、GCC、Ninja、CMake 3.26 以上、Python 3.10 以上和系统 libcrypto.so.3。FROZEN 包含 IREE 3.12.0 与 flatcc 源归档，VENDOR 含外部 xtcl/include 和 xre 目录，RUNTIME 为通过审核的 packed-host/release，OUT 为未创建的目录。[runtime.sh](runtime.sh) 核对两份源归档摘要，仅静态链接 IREE runtime 依赖。上游许可及归属沿用 [KL1 构建说明](../../tools/kl1/README.md)。

```sh
bash compiler/iree_fleet/build.sh "$FROZEN" "$VENDOR" "$RUNTIME" "$OUT"
python3 -B compiler/iree_fleet/check.py "$OUT"
python3 -B compiler/iree_fleet/test_compare.py "$NATIVE_BUILD/mock" "$OUT/mock"
```

若需额外测试 HAL 资源错误，在构建前先执行 `bash compiler/iree_fleet/runtime.sh "$FROZEN" "$WORK"`，把新建的 WORK 作为 build.sh 的第五个实参，构建后执行 `bash compiler/iree_fleet/test_hal.sh "$WORK" "$RUNTIME/ptq.bin"`。此测试使用真实 VMFB 和 HAL，回调只计数。它检查地址及护栏相交、越过低 32 位、标识重复或失效、镜像错误、线程所有权、第三次提交失败后的截止与重复调用。模拟 SDK 测试另覆盖 20 种错误、正常执行的 0、1、8、544 块及生产权重摘要拒绝。模拟数据只有首块来自真实切片。

[adapt.py](adapt.py) 核对原生 gate.c、pins.h 与 build.sh 的摘要，构建时只在输出目录展开 [driver.inc](driver.inc) 和共用块处理代码。可审查生成的 gate.c、adapted.sh 与 hashes.txt。两条入口均经 GNU ld 包装记录应用调用 XRE 的次序和时间。模拟 SDK 及修改过的模拟权重摘要只用于 mock 子目录。

## 执行与内存

[graph.py](graph.py) 从 HAL 层生成固定程序并调用 iree-compile。VMFB 中的 record 录制一条 dispatch。single、eight、full 入口分别包含 1、8、544 次队列调用。full 只调用一次 VM，逐次执行同一命令缓冲。[hal.c](hal.c) 基于 [固定双投影 HAL](../../backends/kl1/hal.c) 改写，加载器要求唯一格式和相同镜像字节。命令在录制后持有三个实际设备视图，进入队列时重新核对设备、地址、句柄、顺序和剩余次数。Rust 持有所有物理分配，HAL 释放借用引用。

每块由队列回调推进权重切片、输出填毒、读回检查、必要的首次绑定、Rust 提交与同步及完成后审计。代码和激活跨块常驻。前块完成等待和全量读回后才能覆盖权重与输出。每块三段闭区间分别表示准备、执行、读回，规划器验算带护栏的逻辑活跃容量为 44,160 B，实卡通过四个独立地址核对范围。plan.json 的偏移是等价打包布局，不代表四个实际地址相邻。整层预计 H2D 20,200,320 B、D2H 48,046,080 B，包含护栏、读回审计和填充。该实现从 HAL 开始编译，切片和搬运由固定回调执行，没有通用目标代码生成、自动 Stream 调度或多流并发。

## 设备与计时

设备负责人在已核验的 PD1 独占窗口中使用 release/k2rt-gate，参数与原生程序一致。第一个参数为 0、1、8 或 544，第二个为原 GGUF 路径。0 只录制、校验及绑定，不启动设备计算。每臂使用独立空目录。现场设备、进程身份、逐队列增量和恢复状态由窗口记录另行核验。

```sh
python3 -B compiler/iree_fleet/compare.py "$NATIVE_RUN" "$HAL_RUN" --tiles 544
```

比较器逐条重放两个目录的 xre.csv、timings.csv、receipt.json 和 y.bin，另核 HAL 的 hal.json。计时均为宿主纳秒，含跟踪开销。first_sdk_to_last_sdk 从首次设备设置到流销毁，含 HAL 建图和释放。tile_wall 从首块准备到末块审计结束，包含中间各次 VM 队列控制、上传、下载、同步和检查。run_through_wait 只累计 Rust run 到等待返回，各次 VM 入队开销在此区间之外。cpu_oracle_before_open 单列参考生成，prepare_before_oracle 单列模型读取和摘要检查。sdk_h2d 与 sdk_d2h 是复制调用区间的总和，与其它计时重叠。多次运行按顺序分别保留，不能据此推断整模型速度或无跟踪开销。
