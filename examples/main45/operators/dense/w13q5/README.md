# W13 Q5_K 单行异步 owner

入口覆盖 K2048 N12288 与 K4096 N2048 两种固定规格。两规格分别借用相应 CL 转换、CL fold，并共用原 17 参 W13 SDNN。映像表包含符号、引擎、网格、原始和装载哈希、ELF 哈希与参数种类。[映像清单](images.csv)

`k2rt45_q5k_w13_k4_m1_submit_v1` 对整个请求进行元数据校验、通过 owner 原子保留写入、预验三次发射，再按转换、W13、fold 的顺序提交到同一 PD。成功返回 `K2RT45_W13Q5_SUBMITTED`，`stats.launches` 为 3，Y 仍处于保留态。owner 保持绑定、请求、视图、映像和会话有效，使用原 provider 在同一 PD 等待一次，再把实际等结果传给 `k2rt45_q5k_w13_k4_m1_complete_v1`。只有 complete 在实际队列清空、三次发射和一次等的计数核对通过后返回 `K2RT41_OK`，此时 `finish(1)` 只发布 Y。Q、aux、subset 和 P 作为私有临时空间管理。两入口都不调用设备等待。

保持 `binding.active` 和 `binding.before` 初始为零。`binding.shape` 选择 QKVZ 或 Out，三个绑定句柄须属于该规格和同一会话。`acquire` 核验实际映像、内存归属、物理范围、身份和读写代际，校验三片权重来自同一原 Q5_K 张量，并检查已经允许的有限 Q8_K 和 FP16 内容、单位尺度及参数值。一个有效 lease 独占该会话到完成。约定不存在头尾区域别名或其他操作。对同一等待中的请求提前调用 complete 会继续返回 `SUBMITTED`。预验后遇到发射、等待、状态或计数异常，绑定进入退役并执行 `finish(0)`。owner 保留可能仍在途的资源直至退役完成。

| 视图顺序 | 类型 | 尺寸布局 |
| --- | --- | --- |
| x | Q8_K | 单行 `K/256` 个 292 B 块，尾补至 64 B |
| low | Q5_K | 按 `[N/32,K/32]` 排列的 512 B W13 signed nibble 面板 |
| header | Q5_K | `[N,K/256]` 原 16 B GGUF header |
| high | U8 | `[N/32,K/32,4,32]`，每组四个高位 mask 字节 |
| unit | F16 | `[N/32,K/32]` 的 64 B 单位尺度面板 |
| params | F32 | `[1,16]`，1、1，其余为零 |
| q | I8 | `[1,4×K+1024]`，W13 Q 两平面及零尾 |
| aux | Q8_K | 一个结构块，`K/256` 个 FP32 gain、`K/32` 个 I32 和，补齐 64 B |
| subset | I16 | `[K/256,8,8,16]`，K256、K32、K4、mask |
| p | F32 | `[N/32,K/32]` 的 128 B 整数值部分积面板 |
| y | F32 | `[1,N]`，有序 FP32 结果 |

`bash build.sh PROVIDER17_SOURCE_ROOT DENSE41_INCLUDE_DIR NEW_OUT` 编译两份一致的静态库，并在 GCC 下分别以 `-O0` 和 `-O3` 跑 UBSan 宿主测试。测试覆盖两规格和两个 PD，检查所有 launch ABI、外部完成、错误规格和内存元数据、三阶段拒绝、状态漂移及发布与退役。构建验证静态库没有 provider 等待、传输或资源所有权调用的链接依赖。
