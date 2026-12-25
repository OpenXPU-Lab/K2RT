# 同一位置的 FFN 算序复验

`python -IB tools/hpc/test_ffn_order.py` 只用标准库。独立的 `ffn_order.compare(all_row, last_row, rows=17, eps=..., final_eps=...)` 接收两份字典。每项是一个位置的小端连续 F32 字节串，行宽 2048，只有 gate、up 和 glue 为 5632 或 6144。两种 epsilon 分别来自 FFN 和输出层。传入实际的末波行数，范围 2 到 129，不得用整段前缀长度代替。仅适用于未缩放残差、Stack 1.3 普通路径、Common 5287 的默认 RMS、V7 和逐行双通道 W8。调用方先独立核对后端、构建、映射、环境、原权重与输入摘要、位置、序列、回放、日志和同模式完整交付，且两次调用只允许改变输出选择。不得将工具返回当作准入证明。

| 键 | 对应的行 |
|---|---|
| x、o、res1 | 末层输入、O 投影结果、第一次残差 |
| rms、gamma | 权重相乘前的 RMS 结果、乘权后送 Gate 和 Up 的输入 |
| gate、up、glue | 两个兄弟投影及 SwiGLU 输出 |
| down、res2、final_rms | Down 结果、第二次残差、最终 RMS 的未乘权临时行 |

最终乘权后的 hidden 与 GGML 头归上层验证。若有输入错位或缺失，整次对照无效。比较保留有符号零，拒绝非有限行和需要次正规数的 RMS 算术。不写出激活值。

## 如何解释结果

- `runtime/kv_cache/kl1/block61.inc` 的末层选择在 O 后、第一次残差前生效。Stack 的 `stack62.inc` 还用该行数执行最终 norm。`residual_mismatches` 分别核对两处逐字加法。`word_differences` 是两份观测之间的差异，`first` 将 Gate 和 Up 视为并列。
- `ops61.hpp` 调用 Common 的 `elementwise_impl`。宽 2048、未覆盖 `KUNLUN_RMS_NORM` 时，1 至 16 行分成 64 路，其中 16 个核各取 128 个元素按 8 道累加，再顺序合并局部和。17 行以上由逐行核跨 4 个 512 元素段保留 8 个累加器。两条路径均按乘法、加法、平方根和倒数各自舍入到 FP32。单行权重乘走普通核，多行在 `KUNLUN_BROADCAST_VECTOR=1` 下走广播核。上游 f68 的 GGML CPU 另用 `ggml-cpu/ops.cpp` 中的 `ggml_compute_forward_rms_norm_f32`，行内平方再累加到 `ggml_float`，类型见 `ggml-cpu/vec.h`。这里两种设备归约均由 Common 发起，头部的 CPU 路由不会影响它们。
- 每次 `native_mismatch` 都用该臂的真实残差和实际物理行数。把残差固定，仅换另一行数的树，得到 `alternate_mismatch`。两种树均命中时不能由结果反推分派。平方和与倒根的 ULP 差按原树减替换树计算。最终 RMS 的两份输入可能早已不同，故其跨模式差异不能独立归因于末次归约。
- `q4-common.inc` 的 `common_execute` 在 F32 输入、K2048、V7 权重启用下，M1 用 K32 分块峰值、126.999 除峰值的编码倍率、峰值乘 1/127 的尺度和 A8W4 分块点积。Gate 和 Up 均走通用 GEMV。M≥2 在 W8_PP、W8_PT、W8_QUANT_SDNN 均开的逐行路径上，用整行峰值加 1e-12，按 127 和 254 两级生成高低码，原 V7 预缩放值重展为 W8，计算 2M 行 FC，再合并输出。权重扩展、点积与归约也随之改变。即使 gamma 一致，两个投影也不能假定同序。
- `predicted_codes.same_input_high` 在每份 gamma 内比较两路高码。尺度不同，码不同的数量不是精度。另把两份 gamma 送给同一编码器，在 `m1` 里分列码与尺度，在 `pp_peak` 里核对峰值。`pp_codes` 给出两份输入在相同假设下的高低码差异。split 与 contracted 分别假设乘加分步或单次舍入，even 与 away 区分低位中点的舍入。算术来自 Common 的量化公式。没有设备中间码时只能报告预测，不能用假设挑选最接近的结果，也不能据此宣称完整 GEMM 误差已经还原。

## 保持末行同序的最小对照

前置波均用 NONE，最后一波用物理 ALL，待完整输出规范化后截取最后一行。头只取一个输入时，应单独对照同一隐藏行的单行 Q6_K 头。与全波词表逐字对照还须保持原头行数和分派。若前置波曾交付多行，应另核其输出选择对后续缓存、资源和命中的影响。此方案无需新增内核或 C 表枚举，必须记录真实设备返回行数、头行数及物理下载量。不得给现有 LAST 偷换算序。所有教师、截尾和重放均保留原 M1。物理 ALL 首波不预热 M1 分支，冷态第一个单行仍须按真实日志核回退。
