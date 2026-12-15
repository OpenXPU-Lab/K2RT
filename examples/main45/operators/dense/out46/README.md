# GDN Out K4096 N2048 异步 owner

两个规格共用 `k2rt46_gdn_out_m1_submit_v1` 和 `k2rt46_gdn_out_m1_complete_v1`。owner 在借用的 MAIN41 会话内将正确的映像绑定到指定 PD，设置 `format=K2RT46_OUT_Q4` 或 `K2RT46_OUT_Q6`，并初始化 `active` 与 `before` 为零。映像清单区分 Q4 的两个 CL 映像、原 17 参 W13、Q6 的 quant 和 onchip，分别钉住原始映像、装载映像、ELF、网格、入口和参数种类。[映像清单](images.csv)

| 规格 | `front` | `w13` | `ordered.kernel` | 同一 PD 上的发射顺序 |
| --- | --- | --- | --- | --- |
| Q4_K | encode，CL 4×16 | sdnn，原 W13 4×8 | fold，CL 4×16 | encode → sdnn → fold |
| Q6_K | quant，CL 4×16 | 零 | onchip，SDNN 4×8 | quant → onchip |

`submit` 对元数据和视图完成校验，要求 owner 原子保留写入，预验全部发射，再异步提交。`K2RT46_OUT_SUBMITTED` 表示已发射并仍持有 lease。owner 在同一 PD 调用原 provider 等待一次，将其返回值传给 `complete`。`complete` 对照提交前计数确认预期发射与唯一一次等均完成，然后 `finish(1)` 只发布 Y。两个入口均不等待、传输、分配、注册或关闭会话。外部等失败、部分提交、计数异常或 provider 状态错误时，绑定标记退役并调用 `finish(0)`，owner 留住可能仍在途的资源。该接口的 `SUBMITTED` 返回值属于异步 API，`complete` 成功才使用 `K2RT41_OK`。

owner `acquire` 验证映像身份、实际地址与同一 PD、真实物理不重叠、代际及最近读写版本。Q4 的两权重平面须源自同一 Q4_K 张量，其原 Q8_K 码已验，unit 为 FP16 正一且 params 为 `[1,1,0,…]`。Q6 权重和尺度须源自同一 Q6_K 张量，X 为已验单行 F32，quant 的 dtype 绑定为常量零。三次或两次发射在同一流有序完成。lease 期间会话供当前任务独占，绑定、请求与地址保持有效至完成。

## 视图顺序和命令

| Q4 视图 | Bytes | 布局 |
| --- | ---: | --- |
| x | 4,672 | 原 Q8_K 16×292 B |
| low | 4,194,304 | 64×128 个 512 B signed nibble W13 面板 |
| header | 524,288 | 2048×16 个 16 B 原 Q4_K header |
| unit | 524,288 | 64×128 个 64 B FP16 单位尺度面板 |
| params | 64 | 16 个 FP32 W13 参数 |
| q | 17,408 | 原 W13 第一、零第二平面和尾部 |
| aux | 576 | 16 个 FP32 gain，128 个 I32 K32 sum |
| p | 1,048,576 | 64×128 个 128 B FP32 整数低位部分积面板 |
| y | 8,192 | 2048 个 FP32 按 N 行序 |

Q4 三次发射的实际参数为 `encode(X,Q,Aux)`、`sdnn(P,Low,Q,4096,2048,1,0,2048,2,8,1.0f,1.0f,1.0f,1,Unit,0,Params)`、`fold(P,Header,Aux,Y)`。Q、aux 和 P 留作私有临时空间。

| Q6 视图 | Bytes | 布局 |
| --- | ---: | --- |
| x | 16,384 | 4096 个 F32，单行 |
| w | 8,388,608 | signed I8 `[64,256,16,32]`，N32 tile、K16、K、N |
| scale | 2,097,152 | FP32 `[64,256,32]`，按 K16 和 N lane |
| q | 262,144 | signed I8 `[256,32,32]`，每个 K16 激活组按物理行复制 |
| as | 1,024 | FP32 `[256]`，quant 的每 K16 gain |
| y | 8,192 | 2048 个 FP32 按 N 行序 |

Q6 执行 `quant(Q,AS,X,4096,0)` 与 `onchip(Y,W,Q,4096,2048,Scale,AS)`。q 与 as 是私有临时空间。onchip 采用原 Q6 的片上 K16 规约，使用单独 numeric contract。

Q6 K4096 N2048 的静态范围验证覆盖 quant 16 个活跃 worker，onchip 每 tile 两个 chunk、每簇 32 个 task。L1D/L1E/L1W/L2_0/L2_1 高水位分别为 262,144 / 131,072 / 131,072 / 131,072 / 32,768 B。范围证明记录 SHA-256 `5e895372aea893b53ed9288a8f6fa5c57776f8a73ad0d300042388d75fdb0e39`。两条单等链的 Native 设备验证见 [Dense11](dense11/README.md)。owner 封装单独使用宿主测试。

`bash build.sh PROVIDER17_SOURCE_ROOT DENSE41_INCLUDE_DIR NEW_OUT` 双构建并比较静态库，在 `-O0` 和 `-O3` 下运行 UBSan。测试覆盖两个 PD、两个规格、ABI、无中途等待、严格的一次外部完成、错误元数据与部分失败退役。模型和权重由外部提供。

Q4 复用 `../w13/affine.h` 的 `k2rt42_pack_affine_w13(4, ...)`，掩码传空指针和零容量。Q6 用 [pack.h](pack.h) 的 `k2rt44_pack_q6k_out_onchip` 装载。运行 `bash build_pack.sh NEW_OUT` 可测试并构建加载静态库。Q6 每层原件 6,881,280 B，W 和 Scale 合计 10,485,760 B，增加 3,604,480 B。七层同时保留会多占 24.0625 MiB。实测只复用单层权重槽。

原 W13、社区 quant 与 onchip 映像由调用方复用，按 images.csv 逐项核验。量化采用原始 FP32 输入，每 K256 按绝对最大值除以 127 得到尺度，取整与 GGML Q8_K 不同。每个 K16 按激活和权重尺度反量化。两段 P128 先按相同位置相加，再由 64、32、16、8、4、2、1 的半区树归约。
