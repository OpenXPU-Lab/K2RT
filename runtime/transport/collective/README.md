# FP32 两域设备求和扩展

**本版只通过了离线模拟，未在设备上验收。** 现场处于全卡暂停状态。没有在真机上执行本扩展，实际队列计数、数值、吞吐和释放结果仍待核实。

## 安装与复核

Linux x86-64，在 K2RT 根目录执行 `bash runtime/transport/collective/build.sh OUT BASE MOCK`。BASE 是已安装的 K2RT 目录，MOCK 是对应的驻留张量模拟构建目录。省略 MOCK 时只构建并检查依赖。此轮以 integrated4/install 与 r3/resident/mock 配对，两套 libk2rt.so 和 libk2rt_tensor.so 已逐字节比较。真实部署只需把 OUT/bin 的两个文件与 BASE/libk2rt_tensor.so 同目录安装，把 OUT/include/k2rt_collective.h 放入 BASE/include。原有 libk2rt.so、libk2rt_tensor.so、k2rt-tensor-worker、公开头文件保持原样。模拟目录和注错 worker 不进入安装包。

- `python3 -B runtime/transport/collective/replay.py OUT` 复核已保存的 mock.json、原始 stdout/stderr、收据和安装件摘要。只读，不执行二进制。
- `python3 -B runtime/transport/collective/verify.py OUT` 重新运行模拟器，写入新的模拟日志。请使用独立构建输出目录，保留原始证据。
- 程序名为 `k2rt-collective-check`，一个位置参数。下表是准入候选和模拟观察值。以后如有授权且解除暂停，窗口证据可用 `python3 -B runtime/transport/collective/verify.py CASE STDOUT SUMMARY_JSON` 检查。每端实际任务数从完整窗口的八队列增量计算，与 SDK 调用计数分开列出。

| CASE | 计算 | 形状 | 归约行数 PD0 / PD1 | 集合内 SDK 调用 | 含后续消费的 SDK 调用 |
| --- | --- | --- | --- | --- | --- |
| scatter | ReduceScatter SUM | 129 × 256 | 64 / 65 | 2 / 2 | 3 / 3 |
| all | AllReduce SUM | 129 × 256 | 64 / 65 | 3 / 3 | 4 / 4 |
| single | AllReduce SUM | 1 × 256 | 1 / 0 | 2 / 0 | 3 / 1 |
| tail | AllReduce SUM | 1025 × 2048 | 512 / 513 | 3 / 3 | 4 / 4 |

另有 alias、negative、pressure、late、fault 等离线测试。测试程序为 CPU 独立构造有正有负、二进制可精确表示的样本和参考；逐项检查两个输入未变、全输出与后续设备 Scale 的结果。对 AllReduce，两个设备各自用完整副本做 Scale，以排除只读首个副本造成的误判。

## 合同

`k2rt_collective_get_api` 协商主版本 1、次版本 0。在现有张量上下文打开线程调用 `reduce(ctx, operation, K2RT_COLLECTIVE_F32, pd0, pd1, &out, &receipt)`，out 初值为零，两块结果区互不重叠。输入是分别驻留 PD0、PD1 的等形二维连续 FP32 贡献，可用有偏移的连续只读视图。拒绝同存储、错误归属、未初始化、其它精度和形状不合的请求。输出是独立的新张量，沿用原有框架接口继续运算或释放。

1. ReduceScatter 依次把两个输入用原有 move 重排为 ROWS，核对两个实际分片完全一致，再通过 like 申请相同行边界的结果。单行无法提供两个非空分片，显式拒绝。两个域各自的 Rust 租约与已有设备进程/流保持原身份。
2. graph 提交一条 ADD，两个域对本地行并行执行 XDNN 求和并显式等待。算术阶段检查主动 H2D、D2H 均为零。仅在共同完成后释放两个中间量。AllReduce 额外调用 move(REPLICATE) 合并各端行。单行 AllReduce 改为 PD1 贡献移动到 PD0、单端求和、广播。
3. 跨域每块最大 4 MiB，先 D2H 到共享窗口，宿主 memcpy，后 H2D。CPU 不做集合算术。多行 ReduceScatter 的跨域有效负载合计为一张输入，另有等量本地 D2D。多行 AllReduce 包含第二次等量交换和本地 D2D。129 × 256 的 AllReduce 每端显式 H2D 与 D2H 各 132096 B，本地 D2D 分别为 131072 和 133120 B。收据分别列出预处理、聚合、每端字节和等待次数。额外占池峰值含结果与对齐，不含不可观测的 SDK 工作区。
4. 两次独立重排可能因容量或碎片得到不同边界。这种情况返回 K2RT_NOMEM，不发布部分结果。非终止错误回滚已取得的临时张量。单侧提交或等待异常时原所有者退役，禁止重试和复用未证实完成的租约，按原有 close 合同清理。模拟验证包括两次重排后的不足、求和后聚合时的不足、复制与求和阶段各自的提交及等待错误。
