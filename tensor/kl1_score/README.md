# KL1 有序 Attention QK 与 PV

QK 由 4 簇 × 16 核处理 `(query head, 最多四个查询行, 16 个 score 列)`。每个 worker 将当前 K 行保留在 LM，并用于该任务内所有查询行。单个分数保留原来的四个 FP32 累加器、通道顺序、成对加法和最终缩放。score 矩阵按 `[query head, T, ceil((past+T)/16)*16]` 存放，填充列写零。

PV 的任务是 `(query head, 最多四个查询行, 最多 64 个通道)`。任务内多行共享每次 V DMA。每个输出仍按因果前缀，在每 16 个概率内按原 token 顺序先乘再加，再按分段次序累加。SIMD 的各 lane 对应独立通道，乘法与加法分别执行。Q、K/V、PV 输出的布局分别为 `[T, query head, dim]`、`[past+T, KV head, dim]`、`[T, query head, dim]`。

QK 的参数依序为 `Q, K, scores, T, past, query_heads, kv_heads, dim, scale_fp32_bits`，共 12 字。PV 为 `P, V, output, T, past, query_heads, kv_heads, dim`，共 11 字。入口都是 PC0。T 可取 1–32，`past+T` 最大 131,072，query heads 最大 64 且能被 KV heads 整除，head dim 为 16–256 的 16 倍数。三份设备数据各自须 64 B 对齐、互不重叠且处在一个 4 GiB 地址窗内。

宿主回放比较了 20 个算子和形状组合。原版尺寸直接调用原内核源码，额外头数和维度使用独立宿主实作。所有 FP32 输出逐位相同，模拟 DMA 验证长度、地址和读写边界。T28/past0 的 QK 读量由 6,651,904 B 降到 2,064,384 B，PV 由 3,366,912 B 降到 999,424 B。T1 下 QK 重读查询块，PV 的通道分块重读概率。设备延迟按前填和单行分别观察。宿主核验

两次独立冷构建生成相同候选 ELF 和载荷。QK 4,056 B，PV 4,980 B。对照载荷 SHA 与原已锁定 v0.3 QK/PV 相同。`score06.py` 核对源码、两份 ELF 与载荷、入口和 SDK，再沿显式流交替发射原版与候选，并核对每次完整 FP32 输出和护栏。非原版几何对照使用独立宿主参考。冷轮单列，后续轮次留各自的提交和尾等时钟。冷构建

原版几何的 T28/past0 和 T1/past27 在两域共通过 64 次实发，逐位核验 1,187,840 个 FP32 输出字。下表分别列出两域三个热轮的中位数，从原厂参数提交前计到显式流完成，单位 ms。前填回执 · 单行回执

| 场景 | 算子 | PD0 原版 / 候选 | PD1 原版 / 候选 |
| --- | --- | ---: | ---: |
| T28 / past0 | QK | 2.112 / 0.647 | 2.112 / 0.647 |
| T28 / past0 | PV | 2.473 / 0.441 | 2.473 / 0.439 |
| T1 / past27 | QK | 0.112 / 0.086 | 0.111 / 0.084 |
| T1 / past27 | PV | 0.198 / 0.085 | 0.198 / 0.083 |

24/8 头 d80、12/3 头 d64、4/4 头 d256 及 32/4 头 d128 四组其它几何，在两域共 32 次实发、909,312 个 FP32 字与独立宿主参考逐位匹配。通用形状回执

`program.catalog(directory)` 用双冷归档生成运行时镜像表。`program.rewrite(cmd, heads, kv_heads, dim, scale)` 将一个已下沉的原版 QK/PV `Launch` 改成对应候选，保留所属设备和三份视图，校验各视图和参数跨度。

```sh
bash tensor/kl1_score/build.sh /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz /out
python3 -B machine/score06.py TAG --shape 28 0 16 2 128 --rounds 3
python3 -B machine/score06.py TAG --profile general
```
