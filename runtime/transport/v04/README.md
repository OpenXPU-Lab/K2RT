# KL1 同卡 peer 传输单次探针

探针通过公开 `xpu_memcpy_peer` 测量一个方向与载荷。支持 4 KiB、64 KiB、1 MiB、8 MiB。窗口负责人先确认加载中的 KL1 模块、XRE、同卡双域、独占及健康。探针持有两端 HBM 分配，各分配前后各有 4096 B 护栏。提交前完整回读初始内容，完成后比较整个源分配、目标有效载荷和两个目标护栏。

```sh
sh runtime/transport/v04/build-peer.sh "$XRE/include" "$XRE/so/libxpurt.so" "$OUT"
```

`peer-case DIRECT SRC_PD GENERATION BYTES PD0_ORD PD0_PCI PD0_MODEL PD1_ORD PD1_PCI PD1_MODEL` 每次只发起一次 peer 复制。`DIRECT` 代表应观察到的参数值。探针读取 `kl1_p2p_direct` 和 `kl1_p2p_stub`，要求前者等于请求值，后者等于 0。

`peer_start` 和 `peer_return` 输出实际源、目标和长度。`peer_api_ns` 是宿主 `CLOCK_MONOTONIC_RAW` 对 SDK peer 调用的计时，初始写入、两端默认队列同步、控制输入与核验分别在计时区间外。`verified` 给出数据与护栏结果，`exit.status=0` 表示两端显式释放也成功。

开启直连时，`peer_return` 后等待控制器输入。控制器须从本启动周期的独占日志增量中匹配唯一 `P2P direct ok`，逐一核对源 ordinal、两端地址和长度，排除失败或回退，然后写入一行 `release`。参考驱动的 SSE-DMA 超时路径没有证明初始 DMA 已取消，SDK 的回退可能仍返回成功。缺少完成证据时保留进程和两端原分配。`machine/peer_guard.py` 持有原共享锁、由普通账户执行探针，并恢复临时 direct 设置。`direct=0` 且已匹配当前模块时，公开入口走内核 EDMA 暂存。两种结果按同一 SDK 区间和唯一有效字节计算。
