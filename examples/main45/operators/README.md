# MAIN45 operator trials · 算子实测与复验

These opt-in sources do not alter the [service](../README.md). Run `bash examples/main45/operators/test.sh` from the repository on Linux with GCC/G++ 11, UBSan and Python 3. Host CI tests the interfaces, synthetic failure paths and published arithmetic. The K200 measurements came from separate physical runs on PD0 with PD1 idle. Device image builds require the separately licensed toolchains.

候选均未打开整图默认路由。下表采用同机 GGML 四线程和设备的热调用中位数，单位为微秒。完整区间含输入准备、搬运、提交、等待及结果回收。测量窗口使用固定的真实张量，HC 和共享专家按投影分别回放。多对计时复用同一输入，不能按多份模型样本统计。

| Window | Operator | K × N | CPU4 | K200 | Pairs |
|---|---|---|---:|---:|---:|
| Dense08 | Q4_K QKVZ | 2048 × 12288 | 965.71 | 1125.08 | 144 |
| Dense09 | Q8_0 HC Down | 8192 × 260 padded to 288 | 151.66 | 279.66 | 24 |
| Dense09 | Q8_0 HC Up | 256 × 8192 | 143.11 | 180.32 | 24 |
| Dense09 | Q8_0 shared Gate+Up | 2048 × 1024 | 135.15 | 168.80 | 24 |
| Dense09 | Q8_0 shared Down | 512 × 2048 | 66.69 | 120.79 | 24 |
| Dense10 | Q5_K QKVZ | 2048 × 12288 | 1158.60 | 7548.60 | 168 |
| Dense10 | Q5_K Out | 4096 × 2048 | 400.44 | 2640.27 | 192 |
| Dense11 | Q4_K Out | 4096 × 2048 | 416.37 | 1000.18 | 36 |
| Dense11 | Q6_K Out | 4096 × 2048 | 549.59 | 705.58 | 84 |
| IQ45P | IQ4_XS QKVZ | 2048 × 12288 | 885.05 | 2344.74 | 12 |
| IQ45P | IQ4_XS Out | 4096 × 2048 | 334.67 | 907.53 | 12 |

- [Dense](dense/README.md) and [IQ4_XS](iq4/README.md) cover 21/30 QKVZ and 27/30 Out matrices on hardware. The remaining 9+3 IQ4_XS matrices have offline checks. Dense08 eliminates the full K32 partial write via fused W13 and EW. Dense10 retains CL correction for high bits. The production vocabulary head has a different shape and its own evidence.
- [GDN](gdn/README.md) chained three genuine layer-0 steps inside each of two components. All 24,576 convolution, 73,728 history, 1,572,864 state and 12,288 output words matched. Convolution and recurrence used independent input packets. The three single-shot submit-to-wait diagnostics include device history writes. CPU convolution only computed the raw output. No end-to-end GDN timing follows from these numbers.
- [MoE](moe/README.md) executed two same-expert M4 groups plus 32 M1 slots over five real layer-7 rows, preserving the ordered output. The measured routed ABI fell from 8.864489 to 8.425792 ms. A separate K256 reduction trial reduced partial writes by 8× but increased elapsed time. The serving graph retains its existing M1 path.

[windows.json](windows.json) retains SHA-256 pins for receipt, worker report, exit snapshot and each ELF/loader pair. HBM is the PD0 binding sample in bytes. Counts include precision, warm-up and diagnostics as applicable. Dense and IQ hot entries store role, execution order and four wall times in ns (A CPU, B K200). MOE46 records native ABI time, MOE48 submit-to-wait time. [check.py](check.py) recomputes medians and counts. No device session runs in CI.

原 IQ45 精度窗因本地导入路径错误保留 HOLD，后续独立回放通过，IQ45P 单独计时。GDN 前两次尝试在首次发射前停止，零发记录单独保留，表内只采用 GDN45R2 的实机读回。三步验证仅在各组件内传递真实状态，卷积到递推之间的完整前后处理仍待实图接入。多行结果只覆盖一层真实路由，不代表整模型前填收益。
