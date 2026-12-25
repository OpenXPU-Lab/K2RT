# 单 PD 与双 PD 的逻辑读取吞吐

归档基线使用 XRE 设备主存分配和 XDNN `reduce_sum<float>`，沿矩阵最后一维做逐行求和，设置 `ncluster=1`、`nsdnn=4`。设备执行交给已核验的独占窗口控制器。基线各进程只通过 SDK 访问本 PD 的所有者分配。

| 档位 | 输入形状 | 每次逻辑输入 | 轮数 |
| --- | --- | ---: | ---: |
| small | 32 × 4096 | 512 KiB | 1 |
| medium | 1024 × 4096 | 16 MiB | 6 |
| large | 4096 × 4096 | 64 MiB | 6 |

每个进程只在选定的 PD 上分配，单独核对设备、PCI 与型号。每个输入元素都是由位置确定的 1 到 128 整数，不能略去任何一项而仍得到同一行和。每行和至多为 524288，任意归约顺序的非负整数部分和都能以 FP32 精确表示。输入前后各留 256 字节，每轮输出独占一段，两端也各留 256 字节。同步后回读完整输入和输出，核对全部保护区。独立 Python 参考按整数求和，按轮紧密拼接小端 FP32 结果，校验实际设备输出文件的长度和 SHA-256。零提交审计只核对分配、传输及释放。

## 计时范围

每个工作进程以主机 `CLOCK_MONOTONIC` 记录每次调用的起点、提交耗时、从提交前到等待完成的总耗时。双 PD 各持独立的 64 MiB 同内容输入。每个进程在上传并等待完成后发 READY，收到启动信号后执行六轮，最后一轮同步完成后发 DONE。外层墙钟从发送第一个启动信号之前到收齐全部 DONE，包含唤醒与通知，排除初始化、上传、回读和数值验收。

- `block_GB_s` 用六轮的逻辑输入总字节除以外层墙钟纳秒。单 PD 分子为 402653184 B，双 PD 为 805306368 B。
- `first` 用每个进程首轮的最早起点至最晚完成。首轮只表示新进程首次调用，未证明缓存冷态。
- `steady` 用各进程第 2 轮最早起点至第 6 轮最晚完成，计入中间间隔。双 PD 分子为 671088640 B。两个进程只在整组起点同步，首轮与后五轮的跨进程区间可能重叠，不能相加还原整组。
- 字节除以纳秒等于十进制 GB/s。分子只计逻辑输入，不计输出与临时读写。重复读取同一输入可能命中缓存，归约、同步、主机调度等也会影响结果。不能由这些数字推断物理 HBM 流量、峰值、硬件并发利用率或模型性能。

## 离线复验

在本目录用 `python -B reference.py` 重算三档完整结果摘要，用 `python -B test_readband.py` 跑正例和篡改测试。离线控制器可导入 `readband_verify.assess(profile, pd, folder)` 复核每个工作进程，或用 `readband_verify.joint(folder, order)` 核对整组时间与结果。完整设备身份、任务计数、共享锁与恢复状态另由窗口回放核对。

## 64 MiB 同输入对照

`bench.cpp` 保留三参数入口及 `ncluster=1, nsdnn=4` 默认值。显式附加 `4 4` 只改 cluster 设置，`1 1` 只改 SDNN 设置。显式配置在 SDK 接收后记录到 stderr。三种配置的输入、归约轴、输出、同步和护栏相同。在获准的后续验证中，以同一二进制倒序重复各对，核对实际任务和全量输出，保留首轮、热轮、同步和双端活动范围。

`row_sum.xpu` 使用同一 4096×4096 FP32 输入并逐项求和。由编译时设定的核数处理交错的 16 行组。输入 DMA 块限于 1、2、4 或 8 KiB，16 个 FP32 行和合并为一次 64 B 输出写。正常算术形态共读 64 MiB，写 16 KiB。固定 4 核/簇、8 KiB DMA 的控制版保留同样的输入输出地址、DMA 尺寸及次序，每包累计首个样本，另用独立预期验收。

`build_row_wasm.py` 使用 Zig 所带 Clang 和 LLD 编译源码为宿主 WebAssembly。检查逐缓存行覆盖、重复读写、非法核数、输入不变、护栏和结果。Wasm 泛型传输代替目标架构的 DMA。另用 `row_kernel.sh` 从固定 XtDK 归档编译真实 KL1 镜像，`review_row_kernel.py` 使用公共 ELF 和 KERNEL 校验，核对固定编译参数、双指针 ABI、补齐区散列、DMA 指令、栈帧及同步。无设备执行权限。

```sh
python -B audit_sources.py "$FLEET_DEVICE_EVIDENCE" "$HISTORICAL_HBM_ARCHIVE" "$OUT/source-audit.json"
python -B build_row_wasm.py "$ZIG" "$OUT/wasm"
node verify_row_wasm.cjs "$FLEET_DEVICE_EVIDENCE/reduce-large-01/pd0/y.bin" "$OUT"/wasm/*.wasm
python -B review_row_kernel.py "$OUT/kl1" "$OUT/kl1/static-review.json"
```

目标构建运行在已存在的本地 `k2rt-language-jammy:20261211` 容器，工作目录为 `/src/tensor/readband`。只读绑定源码根到 `/src`、固定工具链归档到 `/pkg`，新输出绑定到 `/out`。禁网，无加速设备映射，`bash row_kernel.sh` 的完整输出保存为实际 `build.log`。静态审查须位于生成的 ELF、提取的 KERNEL、IR、反汇编和编译收据的同一目录。
