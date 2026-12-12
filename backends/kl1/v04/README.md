# KL1 原生计算 provider

调用方通过 `provider.h` 传入本窗口已核验的逻辑 PD、XRE ordinal、PCI、型号和非零代际。两个设备域可以共用 PCI 和型号。provider 核验实际身份后创建私有流，交给 Rust 缓冲区所有者。调用限于打开进程及线程。

```sh
sh backends/kl1/v04/build.sh "$XRE/include" "$XRE/so/libxpurt.so" "$RUST/libk2rt.so" "$OUT"
```

构建依赖 Linux x86-64 C 编译器、binutils、归档 Rust 库及 `libcrypto.so.3`，无需 OpenSSL 头文件。同一输出目录中的 `libk2rt-v04-native.so`、`libk2rt.so` 和 `libxpurt.so.1` 为配套产物。窗口负责人核验实际文件摘要和装载路径。

调用顺序为打开、分配、绑定已准入代码、预检发射、上传负载、提交、同步、下载、释放和关闭。绑定所需 SHA-256、符号、参数布局、入口偏移和 launch 配置来自独立准入。provider 校验上传副本并读回整个 64 B 对齐后的代码区。参数以连续 4 B 字组织，可携带缓冲区视图、32 位标量或 64 位标量。应用负责内核数据类型、布局、别名与跨度约束。

Rust owner 核验分配基址的 64 B 对齐。`k2rt_v04_validate_launch` 可以在首个提交前检查整个命令序列，每个内核视图都必须位于单个 4 GiB 地址窗口内。跨域复制显式使用宿主暂存。`copy_bytes` 是完成两段传输的有效载荷数，同一字节也计入对应 H2D 和 D2H。代码传输单列。报告的时间来自宿主单调时钟，各项时间可能嵌套。`waits` 包含显式同步和故障后的 Rust drain，正常上传内的默认流同步计入上传时间。

设备错误保留首条故障。可等待当前已发射的命名流或 Rust 通道。两个归档 XRE 版本缺少可证明的函数退役接口。尝试注册后，代码内存、SDK 保留的符号字符串和所在流继续有效，关闭返回 `K2RT_BUSY`。仍可回收已静止且所有权明确的数据和其它干净域。失败复制、分配失败时返回未知指针及消费型释放失败都会留下相应不确定状态。

`check-sdk.sh` 静态编译并核对 ELF 导出。`host-check.sh` 使用归档 Rust 库和 CPU XRE 替身验证 ABI、双域、错误、同步和资源回收。替身只可用于离线检查。

## SDNN 绑定与图重放

构建时向 `build.sh` 设置 `K2RT_ENABLE_SDNN_BIND=1`。首次打开前设置 `K2RT_V04_ENABLE_SDNN=1`，随后通过 `k2rt_v04_bind_sd` 绑定经独立准入的 SDNN 镜像。Python 入口使用 `Native(..., replay=True, sdnn=True)` 和 `bind(..., engine="sdnn")`。进程在首次打开时固定镜像引擎和驻留策略，CL 继续走 `k2rt_v04_bind`。默认单引擎模式的隔离覆盖整个进程的镜像注册生命周期。

混合图需要在新进程首次打开前显式设置 `K2RT_V04_MIXED_ENGINES=1`、`K2RT_V04_RESIDENT_IMAGES=1` 和 `K2RT_V04_ENABLE_SDNN=1`，并使用 `Native(..., replay=True, sdnn=True, mixed=True)`。同一个域内的 CL 和 SDNN 共用有序流。注册同时检查镜像引擎、符号、摘要、PC 和参数布局，拒绝跨引擎复用同名程序。[跨算子驻留示例](../../../examples/dataflow/README.md)

SDNN 和 CL 共用设备授予、Rust 代码与数据缓冲、显式流、代码摘要与填充读回、图预检、提交和完成边界。每个发过任务的流均在图内显式等待。驻留模式的关闭回收本轮数据，已注册代码与原流保持到进程退休。


## Independent same-domain launches

The graph command `K2RT_V04_GRAPH_AUX` (kind 7) uses an auxiliary stream under the same domain owner. The record layout and prior command kinds are unchanged. A graph using it accepts launches followed by one terminal wait per active domain. The owner waits for each active stream separately. The provider checks disjointness of all cross-stream pointer spans within each domain, including constants. A shared physical allocation requires nonoverlapping subranges. Admission still establishes the actual byte range of each argument. Legacy providers reject the new command kind.

The [optional measurement build](study_pair.c) exercises two independently admitted nine-argument jobs with disjoint allocations. It requires `K2RT_ENABLE_PAIR_STUDY=1` at build time. Normal runtime calls use the prepared graph interface. [Hardware results](../../../docs/research/networks12.md)
