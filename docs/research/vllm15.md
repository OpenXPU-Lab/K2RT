# vLLM CPU W8A16 的显式退场与按需 scale 表

对照使用 vLLM CPU 0.25.1、历史 vllm-k200 插件、匹配的 MiniCPM5-2B 权重和缓存。两臂共享相同的 FP16 模型设置、512 上下文和 loopback API。旧 ABI 与 K2RT 都在物理 PD1 执行 W8A16 FC 和融合 SwiGLU。框架继续承担调度、attention、KV、采样和其余宿主操作。 [上轮同模型对照](vllm14.md) · [适配器说明](../../examples/minicpm/README.md)

## 执行合同

按旧 ABI → K2RT → K2RT → 旧 ABI 重启独立服务。两臂使用相同的 `--shutdown-timeout 15`，等本组请求结束后再触发退出。K2RT 候选使用普通 FC 的 AVX/F16C 修正、有界 scratch 租约复用和按需逐通道 scale 表。两组完整窗口的候选 arena 分别为 2688 MiB 和 2492 MiB。单独入口将退出回调注册到当前 vLLM worker，只有该线程持有原句柄时才执行关闭。收到成功状态后原句柄清空。退出时按实际 worker 的日志、原生计数和设备归还分别验收。 [候选环境与退出回调](../../examples/minicpm/README.md)

## 2688 MiB 实机 ABBA

独立复核覆盖四个进程、60 条 SSE、实际 ABI 与 owner 身份以及两域的前后计数。四臂均正常退出，两次 K2RT 都观测到实际 worker 的显式 owner close。两个物理域在退出后均无计算持有者或 HBM 占用，现场服务身份一致。每臂观测到四个 POSIX 共享内存名称，退出后现场无关联残留及新待归属名称，四臂均无 Python resource tracker 警告。 [脱敏实测数据](vllm15.json)

| 指标 | 旧 ABI 两次 | K2RT 两次 |
| --- | ---: | ---: |
| 英文单请求 128 token | 30.44 / 29.72 tok/s | 29.49 / 29.67 tok/s |
| 中文单请求 128 token | 30.14 / 30.15 tok/s | 29.33 / 29.62 tok/s |
| 八个独立并发请求，各 32 token | 151.62 / 150.34 tok/s | 146.58 / 149.69 tok/s |
| 八并发 TTFT 中位数 | 165.34 / 153.22 ms | 162.22 / 159.23 ms |
| 八并发 TPOT 中位数 | 49.11 / 49.94 ms | 51.01 / 49.97 ms |
| 每臂 PD1 发射数，含初始化 | 410,148 / 410,148 | 410,134 / 410,134 |
| PD1 HBM 进程峰值 | 2,681,995,264 B | 2,885,681,152 B |

英文、中文、有序同语言、有序混合语言和受控波次均按请求索引逐 token 一致。独立八并发的第二个 K2RT 臂有两条输出从首 token 起与第一旧 ABI 臂索引不同，在两个 K2RT 臂之间也相差两条。四臂的完整序列多重集和按首 token 到达时间排序的序列一致。严格客户端索引仍保留这一差异。

两次 K2RT 各记录 50,671 次 scratch 命中、382 次未命中，以及 23,606,016 B 的复用区峰值。权重 scale 的适配器累计上传 21,421,824 B，常驻峰值为 21,413,376 B。这些区间计数与表中的整个物理 HBM 峰值分别统计。两次独立八并发的配对吞吐都低于旧 ABI。该比较同时改变了 provider、scale 分配和退出机制，记录支持用相同请求衡量整个候选。

## 2492 MiB 实机 ABBA

缩小 arena 后重跑同一套请求。两次完整窗口使用相同的模型、QCache、框架版本、对应 provider 和运行时库，逐组核对了输入 token。两次候选都显式关闭 worker owner，四臂均正常退出且无 resource tracker 警告。每个物理域恢复零 session 和零 HBM 占用。表中同一列斜杠前后分别是第一次和第二次运行，按相邻旧 ABI 与 K2RT 比较。 [2492 MiB 脱敏数据](vllm15-arena2492.json)

| 指标 | 旧 ABI 两次 | K2RT 两次 |
| --- | ---: | ---: |
| 热身 8 token | 24.15 / 25.22 tok/s | 23.51 / 23.94 tok/s |
| 英文单请求 128 token | 30.17 / 30.18 tok/s | 29.57 / 29.59 tok/s |
| 中文单请求 128 token | 29.94 / 30.25 tok/s | 29.53 / 29.39 tok/s |
| 八个独立并发请求 | 153.65 / 150.10 tok/s | 147.22 / 147.51 tok/s |
| 有序同语言请求 | 154.33 / 153.26 tok/s | 150.92 / 150.97 tok/s |
| 有序混合语言请求 | 146.87 / 148.23 tok/s | 144.15 / 144.45 tok/s |
| 受控八并发 | 151.51 / 150.79 tok/s | 147.83 / 148.36 tok/s |
| 八并发 TTFT 中位数 | 147.41 / 152.00 ms | 184.68 / 161.48 ms |
| 八并发 TPOT 中位数 | 48.92 / 50.06 ms | 50.04 / 50.72 ms |
| 每臂 PD1 发射数，含初始化 | 410,148 / 410,148 | 410,134 / 410,134 |
| PD1 HBM 进程峰值 | 2,681,995,264 B | 2,680,160,256 B |

候选两次的物理峰值均比 2688 MiB 候选少 196 MiB，比同窗口旧 ABI 少 1.75 MiB。两次相邻比较的七组请求吞吐均下降。六组正式负载降幅为 1.37% 至 4.18%。八独立并发的两次 TTFT 和 TPOT 中位数均上升。

单路中英和受控八并发在四臂均按请求索引逐 token 一致。独立八并发中，第一次候选对两次旧 ABI 都有两条输出首 token 索引不同，完整序列多重集与首 token 到达顺序一致。第二次候选对两次旧 ABI 都有一条首 token 差异，完整序列多重集也不同。

有序同语言中，第一次候选与第一次旧 ABI 逐索引一致。第二次候选有两条首 token 分歧，第二次旧 ABI 自身也有一条首 token 分歧。直接以第二次旧 ABI 为锚，两次候选各有一条首 token 分歧。有序混合语言中，第一次旧 ABI 与其余三臂的完整序列多重集均不同，首差分别在 token 0、1、2 出现 4、3、1 次。两次候选和第二次旧 ABI 之间逐索引逐 token 一致。观测范围包含旧 ABI 自身差异。2492 MiB 候选完成在线请求和资源回收，未满足逐索引一致或吞吐持平的验收口径。

### 2304 MiB 启动失败

同一套计划在 2304 MiB 时仅运行完首个旧 ABI 臂。候选成功保留 2,415,919,104 B arena，PD1 采样峰值为 2,483,027,968 B。随后权重上传返回 `K2RT_NOMEM`（-8）。插件记录准备权重失败并尝试配置 CPU 回退，后续 FC 返回已失败 session 的 `K2RT_FAILED`（-5）。进程在服务就绪前退出，候选 SSE 数为 0。该窗口被拒绝，两域随后恢复到健康空闲。 [启动失败脱敏记录](vllm15-arena2304-startup.json) · [返回码](../../include/k2rt.h)

三种预算的采样物理 HBM 峰值都比候选 arena 容量多 64 MiB。固定 QCache 可核对 168 个 INT8 投影矩阵，共 1,981,808,640 B 裸权重。按适配器每矩阵的 padding 和全局 scale 租约计算，这部分为 1,983,916,032 B。动态上传、门控因子、常量、临时区和对齐间隙另占 arena。两次 2492 MiB 候选的 scratch 峰值均为 23,606,016 B，权重 scale 常驻峰值均为 21,413,376 B。现有收据支持确认 2492 MiB 完整运行与 2304 MiB 启动失败，尚无完整租约峰值或最大可用连续区采样。 [W8A16 分配路径](../../tensor/xdnn/w8a16/session.cpp)

## 证据边界

公开数据保留每组 token 分子、客户端 wall 区间、TTFT 与 TPOT 分布、物理队列总数、资源计数及 token 等价统计。采用客户端单调时钟。原始 SSE 可独立核对 token、分块和线上的顺序，复核器依据客户端记录验证时间边界及吞吐分母。完整 SSE、请求标识、token 序列、进程身份和现场日志由测试方私有保存。

## 复算

```sh
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15.json --arena-mib 2688
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15-arena2492.json --arena-mib 2492
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15-arena2304-startup.json --arena-mib 2304
python3 -IB tools/replay_vllm15.py --receipt "$PRIVATE_GUARDED_RECEIPT" --arena-mib 2492
python3 -IB tools/replay_vllm15.py --failed-startup "$PRIVATE_FAILED_RECEIPT"
```

`--recorded` 可离线验证脱敏字段、预算与 profile 绑定、四臂顺序、数字不变量与吞吐计算。给定合格的私有收据，`--receipt` 额外检查启动参数、实际 arena、原始 SSE 和退出日志，并仅输出可公开的聚合数据。2688 MiB 可继续使用原命令和默认预算。实际复现使用相同退出宽限，候选额外设置 `K2RT_W8_LAZY_FACTORS=1`、启用 K2RT worker lifecycle 入口，采集时选择 `--arm reuse`。 [MiniCPM 在线请求入口](vllm14.md#复现入口)
