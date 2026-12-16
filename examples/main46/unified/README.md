# MAIN46 joint execution

The joint profile runs 30 recurrent layers, 17 routed WSD expert layers, a two-domain Q6_K head and optional HC, shared-expert and attention callbacks in the Linux engine process. The host retains the GGML graph and sampling. The other 23 routed layers run on CPU. All figures below are diagnostic. The joint profile has higher latency than the narrower profile on this host. Keep the old build and its weights available.

## Reproduction

1. Run `bash examples/main46/test.sh` from the repository root. This tests the command construction, layout, budget, alias and failure contracts and independently replays the portable counters. No device is opened.
2. Use the wide and overlap sources in [native](../native) with the admitted Native17 provider64 build. Prepare the 30 GDN weight sets in layer order from your own model. Keep arena sizes and 32-bit aperture checks per PD. [build_joint.sh](../native/build_joint.sh) assembles the GDN and routed owner. Use a fresh directory for each variant. Preserve the exact toolchain, XRE and model provenance alongside the build.
3. Apply the [joint HC and QSA stage](hc/README.md) to the isolated output. [HC rows](rows/README.md), [wide QSA](../operators/qsa/direct/unified/prefill128/README.md), [shared overlap](../graph/shared_async/README.md), [normal10](../native/normal10/README.md) and [M32](../native/m32/README.md) have separate staging and evidence requirements. Check the provider exports, activation contracts and program counts before enabling a new composition. An independently tested option does not automatically qualify the Cartesian product.
4. Run `python3 -IB examples/main46/unified/verify.py` to check [the ledger](runs.json). It recomputes rates from totals, checks the 16 physical queue deltas and reconciles launches, waits and hot transfers. Traffic includes validation reads. Owner and CPU wall times can overlap. Do not add them together.

The 128-token attention case uses a real cache mask with 440 prefill panels. The output contract checks finite scores, masked probabilities, their mass and the merged result. Indexer, TopK and KV management stay on CPU. Physical cache extent and visible length differ. Multi-row HC issues six commands per row, with a common fence per group of up to eight. The L39 FFN can have zero rows on intermediate chunks.

The Q5_K normal10 run replaces both projection directions with prepacked W13 digits and on-chip reduction. It excludes the retired W8 EW image. The independent 30-layer capture has identical hashes to the W8 SIMD control. Two projection outputs miss the original CPU tolerance at L8 and L17. Keep this path opt-in.

## 实机范围

单卡双域按层分配，前 22 层在 PD0，后 18 层在 PD1。输出头使用双域。注意力面板固定在 PD0。不同测试使用各自的图、镜像和状态，不把单件结果累加成整图收益。

- 原生 GDN 覆盖 30 层的真实图输入，卷积历史和递推状态按层管理。相同的 74 行负载下，SIMD8 到 normal10 的发射从 24,272 降至 22,052，等待保持 2,220 次。两次回调累计 27.077 和 24.229 秒。真实输入的 CPU 四线程独立复算仍有两个 Y 超限。
- 多行 HC 和共享专家对照保持模型、输入和后端相同。开启后新增 708 次回调，包含最后层无输出行的三个中间块。两条样本逐词元一致，前填从 2.096 降至 1.915 tok/s。
- 128 和 512 词元的两对前缀实验复用了 96 和 480 个词元。与不复用的四次请求相比，77 个采样 ID 全部相同。回答含多余标签或解释，严格检索仍失败。
- M32 使用单条重复正文，CPU 与混合图的下一词元均为 561。它只验证该输入上的分组与下一步生成，不能代表普通提示或长对话。

- 在 23 个 CPU 路由层，图内异步节点可以让 CPU 专家计算和共享专家设备调用同时进行。在 184 次调用里有 132 次区间相交，交集累计 109.299 毫秒。该指标只说明主机观测的并行区间。整请求从 0.2801 到 0.2799 tok/s，保留同步默认。

- 有序队列版本沿用同一张图，QK、Softmax 和 PV 共用一次尾等。170 个面板的实际等待从 510 降到 170，整段等待从 4,786 降至 4,446，发射仍为 66,578。图日志保留原逻辑等待数，实际次数由 owner 根据运行时计数差逐面板复核。两个样本的采样 ID 都不变。

## Deployment and recovery

The [selector](../native/selector/README.md) operates before device allocation. Its inventory pins the CPU engine, graph, runtime, provider and model inputs. It checks each PD's available memory and program capacity. A caller must supply numerical admission independently. The request-level comparison in `joint-auto` applies only to the matched short fixture. The default retains the rollback profile or selects CPU. A runtime fault retires the owner. Discard partially updated sequence state before starting a new session.

[512-key panel reuse](panel512/README.md) and its [ordered variant](ordered512/README.md) are separate experimental profiles. The [repeated-input M32 run](../native/m32/measured/README.md) exercises a separate composition with CPU GDN and HC. No default route is inferred from a component test.

## GDN boundary checks

Run `python3 -IB examples/main46/unified/boundary.py` to recheck the published errors and sample digests. The [lane8 source](../native/lane8/README.md) changes the Q5_K QKVZ reduction on L8 and L17. The second variant also changes their recurrent update and normalization. Each trial processed 74 rows across 30 layers with 420 GDN calls. The independent four-thread GGML reference consumed each layer's own captured input and state at the first single-row boundary. It checks 2,048 output, 24,576 convolution-history and 524,288 recurrent-state values per layer. The relative L2 and maximum absolute limits are 0.0001 and 0.0003 respectively.

| Variant | GDN launches / waits | Layers within both limits | Total GDN callback time |
| --- | ---: | ---: | ---: |
| W8 SIMD8 | 24,272 / 2,220 | 28/30 | 27.077 s |
| W13 normal10 | 22,052 / 2,220 | 28/30 | 24.229 s |
| normal10 with two lane8 front projections | 22,348 / 2,220 | 30/30 | 26.566 s |
| lane8 with alternative recurrence and RMS | 22,348 / 2,220 | 30/30 | 29.413 s |

Both original runs failed the Y checks at L8 and L17. Both lane8 runs passed the fixed tests, and both kept the English sample IDs. The Chinese sequences differed from normal10 at the second sampled token. The incoming states at L8 already differ across variants because prefill uses the selected implementation. The independent CPU comparison controls for those states within each trial. It does not establish free-running equivalence across prompts. Keep both implementations opt-in.

新前投影的两次整图运行中，首个单行边界的 30 层输出、卷积历史和递推状态全部通过原误差门。中文第二个采样词元出现分歧。前填过程已改变部分输入状态，因此每层使用本次实采状态做独立 CPU 对照。这个结果只覆盖指定边界，不足以认定整段生成等价。
