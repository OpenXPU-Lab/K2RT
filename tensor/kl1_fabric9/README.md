# K200 双 PD 互连载荷

`fabric.cpp` 使用同一进程在 PD0 和 PD1 通过原厂 XRE 分配的普通 HBM。每个逻辑通道有独立的源、目标和两个 4096 B 护栏。每轮为每个通道生成新字节，先校验两端初值，再测量搬运，之后重新读回并比较整个源、整个目标有效载荷和目标的两端护栏。最后一轮为每个通道保留 `s{src}d{dst}c{channel}/y.bin`。`oracle.py FLOW BYTES CHANNELS ROUNDS GENERATION` 独立生成这些文件的 SHA-256。

```sh
bash build.sh "$SDK/xre/include" "$SDK/xre/so/libxpurt.so" "$OUT"
fabric9-a ROUTE FLOW BYTES CHANNELS ROUNDS GENERATION LOCK1 LOCK2 [sync]
```

| 字段 | 合同 |
| --- | --- |
| `ROUTE` | `direct` 是带驱动分支证据的 SDK peer。`edma` 是 direct 关闭时的 SDK peer。`host` 用独立 pageable 缓冲逐块 D2H 和 H2D，每块至多 4 MiB，每条腿检查等待。 |
| `FLOW` | `01`、`10` 或 `duplex`。 |
| `BYTES` | `direct` 和 `edma` 至少 4096 B 且为其倍数。`host` 至少 4 B 且为其倍数。单次至多 32 MiB，所有通道每轮有效载荷不超过 64 MiB。 |
| `CHANNELS` | 每个方向 1–4 个宿主调用者，共用同一源 PD 的现有 SSE 锁。 |
| `ROUNDS` | 1–5。 |
| `GENERATION` | 正 uint64，用于核对批次和生成数值。 |
| `LOCK1 LOCK2` | 两个共享锁的继承描述符，顺序与原 `peer_guard.py` 相同。 |
| `sync` | 完成首轮初始化及线程就绪后发 `fabric_ready`，等待 stdin 上 `go` 或 `go <绝对 CLOCK_MONOTONIC 纳秒>`。 |

`fabric_batch_start` 后每笔调用发一个 `peer_return`，携带 `round`、`channel`、两端 PD ordinal、两端原始分配地址加护栏后的有效首地址、长度、SDK 状态和绝对单调时钟。`fabric_batch_return` 收拢最早调用开始和最后返回的区间，给出完整的有效字节总量。同源调用在冻结 KL1 驱动的 `ssedma.lock` 下串行，两个源各自有该锁。时长是宿主观测的调用区间，未分解为设备执行时间。宿主路径另分别计量 D2H 和 H2D 的调用及等待，两条腿各为同一有效载荷字节数。

`direct` 要求 root 窗口先匹配从上一屏障以来的内核日志，按源 ordinal、两端地址和长度逐笔对应唯一 `P2P direct ok` 并排除回退，再向 stdin 发送 `release <round>`，轮次从零开始。每次放行后才允许两端后置等待、数值核验、缓冲复用和最终释放。任何未知完成状态发出 `hold` 并保留所有分配。控制器须延续已有 P2P 窗口的健康、日志完整性、留存和参数恢复合同。`edma` 和 `host` 没有逐轮放行。所有模式均无计算提交，物理计算任务增量应为 `[0,0]`。

显式 SDK peer 的两域验证不能扩展到原生 CL 对端裸读。已准入同步 copy 可以逐 PD 测量本地输入与本地目标。当前缺少跨 PD CL 地址翻译、授权和故障后可恢复的证据，因此本目录没有可发对端 CL 裸指针的入口。
