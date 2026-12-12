# KL1 双投影构建与验收

这是固定的 INT8 两段投影，输入和输出受 [kl1.h](../../backends/kl1/kl1.h) 限制。原生路径直接调用 Rust 表两次。HAL 路径由真实 IREE VMFB 的 `qgraph.record` 和 `qgraph.submit` 持有五个视图并提交两次 dispatch。两个入口共享同一个 Rust 所有者和同一个显式流，提交之间没有主机等待或数据传输，末尾等待一次。HAL 只回收视图。SDK 物理分配与释放由 Rust 调用后端回调。

## 来源

本项目 2026-12-11 的量化对照实验提供了固定镜像编译器、传输源、HAL 模板、HAL 资源包装和标量参考。沿用了原工作区 `k2rt-quant-20261211` 的 `kernel/lower.py`、`transport.xpu`、`admit.py`、`oracle.py` 与 `hal/quant.mlir.in`，修改了 `kernel/build.sh`、`hal/kl1.c` 和测试替身，重新实现了设备所有权与执行接口。HAL 原始源码 SHA-256 为 `430ee2b3635e12f7017306f6ee8e60541192f2ce13a65d8c330480f20b50d8a1`。本目录不改变原权利归属。

构建从外部取得 [IREE v3.12.0](https://github.com/iree-org/iree/releases/tag/v3.12.0) 和 [flatcc](https://github.com/dvidelabs/flatcc) 源包，摘要见 build_hal.sh。分发含静态依赖的成品时须同时保留相应上游许可和声明。XRE、XtDK、模拟器以及私有归档由使用方在外部提供。本目录不包含厂商 SDK，不授权对外分发厂商工具或预编译镜像。

## 复建

在 Linux x86-64 上使用 Rust 1.85.1、GCC/G++ 11、Clang 14、CMake 3.26 以上、Ninja、Python 3 和 IREE 编译工具 3.12。第一步在独立断网容器中运行 `bash /src/build_images.sh`，只读挂载本目录为 `/src`、含已获准工具链归档的目录为 `/archive`，可写镜像输出为 `/out`。脚本只提取 XtDK 及 QEMU 到临时文件系统。以下命令在项目源根执行，`IMAGES` 指向镜像输出，`FROZEN` 包含两个上游 tar 文件。

```sh
bash tools/kl1/build.sh "$FROZEN" "$IMAGES" "$XRE" "$OUT"
K2RT_CODE_AUDIT=1 bash tools/kl1/build.sh "$FROZEN" "$IMAGES" "$XRE" "$AUDIT_OUT"
```

`XRE` 包含 `include/xpu/runtime.h` 和 `so/libxpurt.so`。普通版本和诊断版本使用不同的输出目录。入口脚本调用 compiler/build_plan.sh，检查自动调度的模板，重新编译 VMFB 和 IREE 运行库，匹配 C 与 Rust 的审计开关，链接普通与带跟踪的可执行文件和共享库，最后只运行宿主测试。单独调用 build_hal.sh 而省略 `--template` 时使用固定模板。两类构建的 host.sh 都在独立临时目录加载 CPU 替身，检查真实 IREE、Rust 和已链接 CLI 的行为，禁止将该替身部署至设备。出错时首先核对派生文件和运行时版本。

## 可选的 16 路行分工

`K2RT_ROWS16=1` 选择独立构建的行分工版本。默认仍为固定布局。建镜像时在容器内使用 `K2RT_ROWS16=1 bash /src/build_images.sh`，传入完整镜像目录，包括 ELF、汇编、目标 IR 和入口文件。随后在源码根目录中执行下列命令。分别使用新的输出目录，不要混装两种 Rust 库、镜像或 HAL 程序。

```sh
K2RT_ROWS16=1 K2RT_OPTDIGITS=/absolute/path/optdigits.zip \
  bash tools/kl1/build.sh "$FROZEN" "$ROW_IMAGES" "$XRE" "$ROW_OUT"
K2RT_ROWS16=1 K2RT_CODE_AUDIT=1 \
  bash tools/kl1/build.sh "$FROZEN" "$ROW_IMAGES" "$XRE" "$ROW_AUDIT"
```

[rows16.xpu](rows16.xpu) 保持 4 簇 × 16 核的调用配置。每簇只有编号 0 至 3 的核参与计算，逻辑编号为 `4×cluster_id+core_id`。其余核直接返回。每条写入独占一条 64 B 对齐区域，主机回读时校验各行剩余位置均为零。此映射不提供硬件占用率数据。

| 每个参与核 | 第一段 | 第二段 |
| --- | --- | --- |
| 输入 | 64 B | 1024 B，按行提取前 4 B |
| 权重和位移 | 256 B 权重，64 B 位移 | 128 B 权重 |
| 输出 | 4 个 INT8，补 60 B 零 | 2 个 INT32，补 56 B 零 |
| 编译栈空间 | 448 B | 1216 B |
| 整段镜像和注册长度 | 892 → 896 B | 772 → 832 B |

IREE 仍为两个融合 dispatch 和一个逻辑 64 B 中间量。HAL 将中间量和结果各映射到物理 1024 B，Rust 使用单独的 `--cfg k2rt_rows16` 核验对应容量。五个数据槽加守护区共 8960 B，另有两块代码 1728 B。每轮结果回读 1024 B，拆行和检查零尾计入宿主路径。结束时另审计全部五槽，并保存 `tmp.physical.bin`、`y.physical.bin` 和紧凑格式的 `tmp.bin`、`y.bin`。诊断构建的 `audit-only` 读回全部 1728 B 代码，完成注册后退出，不发射。

构建时 [replay_rows.py](tests/replay_rows.py) 以 12 组输入和两套模拟地址重放目标程序，核对逻辑核分工、局部和全局地址及整行输出。[准入工具](../admission/inspect_kl1.py) 复核两份 ELF、VMFB、镜像及最终程序。提供 [Optdigits 原始压缩包](../../examples/digits/README.md) 时还会通过 CPU 替身运行全部 1797 个测试样本的原生与 HAL 入口。另见 [多层图的 IREE CPU 验证](../../compiler/deep/README.md)。

## 默认布局的取指范围及失败处理

原始 KERNEL 段固定为 500 B 和 340 B，pack.py 与 HAL 逐字节核对原始镜像。设备侧对两段分别补 12 B 和 44 B 零尾，分配、H2D 和函数注册统一为 512 B 和 384 B。先分配并上传两块代码，再分配五个带守护区的数据槽。数据上传共 7104 B，含代码共 8000 B，默认流统一等待。诊断版还会从代码区回读 896 B，核对包括尾部在内的全部字节后才允许注册。这仅验证 HBM 回读和注册参数，无法证明取指硬件可见性或长期可靠性。原始精确长度加载曾触发设备故障，禁止用旧构建重试。

实机执行仅由负责设备窗口的一方在确认身份、独占锁和健康状态后进行。诊断版的 `k2rt-kl1 native|hal INPUT OUTPUT audit-only` 在上传、回读及注册后关闭，零次发射，无输出张量。普通模式最后一个参数为重复次数 1 到 128，读取 `x.bin`、`w1.bin`、`shifts.bin`、`w2.bin`。每轮只读回 y 的 128 B，末尾单独审计五槽并保存 tmp、y、逐轮输出、timing.csv 与 state.json。输出目录需为空。计时为宿主单调时钟，submit 覆盖配置至发射返回，wait 为显式流等待，run 含整图调用，wall 加末次结果传输。所有者的 accepted 指当前或最近一批，成功结束时可能反映最后一次 D2H，累计发射看 launches。

首个设参拒绝时没有在途提交，可以回收。明确已接受部分或完成不明时保留 Rust 所有者，拒绝再次执行。原线程可调用 `k2rt_kl1_drain_last`，不自动重放。失败传输没有已核实的静止证明，后端拒绝以普通等待替代。短进程退出不是设备恢复证明。SDK 函数对象未发现已核实的销毁入口，本实现不自行释放不透明对象，不承诺常驻运行下函数对象的有界回收。

## 独立设参拒绝测试

[setter.c](tests/setter.c) 只用于诊断，单独链接成 `k2rt-setter`。测试程序导出 11 个 XRE 符号，用 `RTLD_NEXT` 解析原始实现并打印每个符号来自哪个共享库。未改动 SDK、驱动、两份产品库或镜像。拒绝发生在宿主，错误码 79 和 80 由测试程序返回。此测试不代表 SDK 自身发生故障，也不验证未确认提交的真实硬件恢复。

在项目根目录运行下面的离线测试。`PROBE` 应为新的绝对目录。此命令只把测试程序和两份产品库放入可执行目录，CPU 替身在临时目录独立编译并随测试结束清理。首轮和第二轮各覆盖原生与 HAL 两条入口。

```sh
mkdir "$PROBE"
cp "$OUT/libk2rt.so" "$OUT/libk2rt-kl1.so" "$PROBE/"
K2RT_TEST_SETTER="$PROBE" bash tools/kl1/tests/host.sh "$OUT" "$XRE/include"
```

经设备负责人核验哈希与动态加载链后，独立程序的调用格式为 `k2rt-setter native|hal first|second`。每次使用独立进程和空工作目录，检查 `xre.csv`、标准输出、错误输出和设备任务计数。测试没有额外的预加载库。两个模式都要有七次分配和对应的七次释放，只有被拒绝的那一行 `arg` 返回非零。该行记录的是产品请求，拒绝后没有转发给 SDK。

* `first` 在第一段的首个参数处拒绝，真实发射为零。正常关闭后调用 drain 得到 `K2RT_INVALID`。标准输出中的 busy=0 和 drain=-1 是未执行对应步骤的占位值。
* `second` 只允许第一段完整设参并成功提交一次，在第二段的首个参数处拒绝。另一条入口必须返回 `K2RT_BUSY` 且不产生新的记录。原线程 drain 必须在释放前成功等待同一显式流，保留原始错误及已接受计数。再次 drain 必须返回 `K2RT_INVALID` 且不产生新的记录。两种模式都检查调用者的整块输出保持原值。

本批两种布局的实机性能、模型范围及构建身份见并行开发集成。
