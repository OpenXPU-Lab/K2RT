# KL1 Q8_0 × FP32 有序投影候选

三个 GM 指针依次传权重、行主序激活、输出，随后是四个 u32 参数 N、K、T、输出行距。工作分发为 4 簇 × 16 核。K 是 128 的倍数，输出组为 32 行或 16 行，前填 T 为 2 至 32，解码 T 为 1。宿主仍负责检查权重、跨度、地址对齐及 4 GiB 孔径。

每个输出沿 K 升序累计。每个 binary16 原始比例先与带符号整数码相乘，再与原 FP32 激活相乘，最后执行 FP32 加法。目标镜像按独立乘加构建。超出 v0.4 SIMD 指数域的输入在同一 KL1 核内按原有顺序继续标量 FP32 运算，前缀和正零处理与 v0.4 一致。

有限 binary16 比例至多 11 个有效位，与 INT8 相乘至多需要 19 位，结果可由 FP32 精确表示。该积是 2⁻²⁴ 的整数倍。SIMD 接收的正规激活以 2⁻¹⁰² 或更大的单位表示，乘积和顺序累加的非零结果至少为 2⁻¹²⁶。激活指数上界按 K 收紧，以原有累加上界阻止溢出。每条 SIMD 累加链的舍入点、K 次序和异常分支入口与 v0.4 相同。

| 构建参数 | 输出组 | K128 面板 | 权重 DMA | 参数布局 |
| --- | ---: | ---: | ---: | --- |
| `32` | 32 | 4352 B | 4352 B | `group32-tile128-block4-col32-row32-q8_0` |
| `16` | 16 | 2176 B | 2176 B | `group16-tile128-block4-col32-row16-q8_0` |
| `interleave` | 32 | 4352 B | 4352 B | `group32-tile128-block4-col32-row32-q8_0` |
| `narrow_il` | 16 | 2176 B | 2176 B | `group16-tile128-block4-col32-row16-q8_0` |
| `bfcode` | 32 | 8448 B | 2 × 4224 B | `group32-tile128-block4-col32-row32-bfcode-q8_0` |
| `bf_il` | 32 | 8448 B | 2 × 4224 B | `group32-tile128-block4-col32-row32-bfcode-q8_0` |

权重依次按输出组、K128 片、四个 K32 子块排列。每个子块先存每行 2 字节的原 binary16 比例，再存按 K 列、输出行排序的码值。紧凑码值为原 INT8 字节。BF16 变体用 2 字节小端 BF16 精确保存整数值，保留原始比例。所有 -128 至 127 的整数均能由 BF16 精确表示。目标端用 32 位读取取得两个 BF16 码，再把对应高 16 位放到 FP32 字中。每个缩放后的权重只在设备本地临时生成。BF16 签名必须由该布局的覆盖检查和装载器接纳。

交错镜像并排推进两个互相独立的 8 路输出累加链。每个 K 相邻列对先执行四个独立激活乘法，再按各条链的原顺序交错执行四次加法。预填在本地直接读取行主序激活，结果也按 token 行存储。

## 离线构建

以只读方式挂载源码到 `/src`、被冻结归档到 `/pkg`，将新证据目录挂载到 `/out`。两次构建使用各自解档目录。

```sh
bash /src/tensor/kl1_projection_perf/build.sh /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz /out/a 32
bash /src/tensor/kl1_projection_perf/build.sh /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz /out/b 32
PYTHONPATH=/src python3 -B -m tensor.kl1_projection_perf.review /out/a /out/b /out/review.json 32
bash /src/tensor/kl1_projection_perf/host-check.sh 32
```

用表中的参数选择其它构建和审查变体。宿主检查用 `host-check.sh 16`、`host-check.sh 32 interleave`、`host-check.sh 16 interleave`、`host-check.sh 32 bfcode` 或 `host-check.sh 32 bf_il`。检查包括独立顺序 FP32、v0.4 共同形状逐字比较、异常激活、输出行距和保护区、DMA 边界及载荷往返。

历史镜像按证据索引中的候选源码复建。独立构建时将该快照置于隔离源码树的 `tensor/kl1_projection_perf/projection.xpu`。保留两份构建日志并向审查传入 `--source` 和 `--build-logs`，可核对快照与两次编译记录的源码摘要。
