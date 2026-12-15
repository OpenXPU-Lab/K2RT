# Q4_K W13 融合 EW 入口

`k2rt44_q4k_w13_ew_m1_v1` 借用同一个 MAIN41 Native 17 参会话。它预验 CL 和 SDNN 两次发射，先将已量化 Q8_K 输入展开为 W13 Q、K32 sums 和 gain，然后调用融合 EW SDNN 生成 Y。只等待一次。入口不包含 P 输出、主机编码或上传下载。操作标识为 `dense.m1`，实现、数值合同和清单 SHA 位于 [owner.h](owner.h)。

两个生产映像在 [images.csv](images.csv)。绑定的 CL 为 4×16 PC0，参数为 `(x,q,sums,gain)`。融合 SDNN 为 4×8 PC0，参数为 `(y,low,q,meta,sums,gain)`。使用 `python3 verify_images.py IMAGE_DIR` 检查 encode.bin/elf 和 ordered.bin/elf。检查包含 ELF、raw 前缀、loader 长度和尾零。保持 images.csv 的 LF 字节。

## 固定 M1 K2048 × N12288 合同

| 名称 | Dtype | Layout | Dims | Byte strides | Bytes | 访问 |
| --- | --- | --- | --- | --- | ---: | --- |
| x | Q8_K | `k2rt.q8k.row-pad2368.v1` | 1, 8 | 2368, 292 | 2368 | READ |
| low | Q4_K | `k2rt.q4k.w13.low.v1` | 384, 64 | 32768, 512 | 12582912 | READ |
| meta | F16 | `k2rt.q4k.w13.ew-meta.v1` | 1769472 | 2 | 3538944 | READ |
| q | I8 | `k2rt.q8k.w13.tail1024.v1` | 1, 9216 | 9216, 1 | 9216 | WRITE |
| sums | F32 | `k2rt.q8k.w13.ew-sums32.v1` | 64, 32 | 128, 4 | 8192 | WRITE |
| gain | F32 | `k2rt.q8k.w13.ew-gain-pad64.v1` | 1, 8 | 64, 4 | 64 | WRITE |
| y | F32 | `row_major.v1` | 1, 12288 | 49152, 4 | 49152 | WRITE |

X 包含 2,336 B GGML Q8_K 和 32 B 零尾。sums 为 K32 整数和的 FP32 值，按每组重复 32 次。gain 包含 8 个 FP32 值和 32 B 零尾。所有视图属于同一 PD、HBM、至少 256 B 对齐。借用方入参里的 owner、generation 和非零 write_id 必须匹配 live view。acquire 还须核实体地址、视图独占与不重叠、设备映像身份、有效 Q8_K 码及尺度，原子保留 q、sums、gain 和 y。finish 成功时只发布 y。已取得保留之后出现预验、发射、等待或计数失败，入口置借用绑定 retirement 标记，调用失败的 finish。

[pack.h](pack.h) 导出 `k2rt44_pack_q4k_w13_ew`。输入为原 GGUF Q4_K 的 14,155,776 B。low 沿用 [相邻 W13 的 affine 排布](../w13/affine.h)。meta 由四个依次拼接的小端 FP16 平面构成，scale 和 minimum 为 `[N/32,64,32]`，factor 和 minimum-factor 各为 `[N/32,8,32]`。原 half factor 按位搬运，整数 scale/minimum 精确转为 FP16。尺寸、别名或非有限 half 被拒绝，输出区不被写入。

## 构建

把当前源码放在 `tensor/kl1_dense_m1/w13ew/`，保留父目录的 `dense41.h`、`k2rt41_op.h` 和相邻的 `w13/affine.h`、`w13/affine.cpp`。执行 `bash build.sh PROVIDER17_SOURCE_ROOT NEW_OUT`，生成双构建核对的静态 owner/pack archive，以及 O0/O3 UBSan mock。mock 核对发射参数、计数、退场和非法输入。设备执行由调用方持有的 Native 完成。
