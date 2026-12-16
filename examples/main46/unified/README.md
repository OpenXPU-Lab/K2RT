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

## Longer panels and measured schedules

The ordered QSA path, retained input tiles and the 302-command GDN profile ran on the same fixed request at four CPU threads. All rows below use 512 prompt tokens, eight sampled IDs and seven decode intervals. Startup adds two rows. The GDN column counts the 30 layers only during prompt processing. Run `python -IB fixed512.py` for the split and `python -IB verify.py` for full device counters.

| Run | QSA input bytes | QSA waits | GDN prefill seconds | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| m43q512base | 2,399,823,360 | 16,830 | 177.755 | 2.313 | 1.590 |
| m43q512a | 1,747,215,360 | 16,830 | 177.823 | 2.321 | 1.618 |
| m43q512o1 | 1,747,215,360 | 5,610 | 177.620 | 2.329 | 1.648 |
| m43q512l1 | 1,747,215,360 | 5,610 | 173.804 | 2.365 | 1.548 |

The first three continuations match. The final run changes the GDN projection implementation. Its first five samples match and the sixth differs. The two lane-preserving projections at layers 8 and 17 raised their combined layer time during prefill from 12.833 to 26.347 seconds. The other layers saved more than the increase. Decode runs after divergence follow different histories. Single runs do not establish a stable speed difference. All four responses failed the exact retrieval rule. Queries beyond 512 keys used host attention in these builds.

The [ordered M32 replay](ordered54/measured/README.md) covers one repeated and one ordinary request. Groups of 32 sharing a weight panel occurred 17 and 12 times respectively. Both domains registered three extra programs on demand on the first request. The initial 104 MiB scratch arena per domain did not grow. In this separate profile, large attention calls fell back to CPU.

The [dual-domain test](dualproof/README.md) places both submissions before the first wait and compares with submitting the second half after the first wait. Each complete vocabulary projection keeps four launches, two waits and the same traffic. The median full call across eight position-matched pairs changed from 10.454 to 5.482 ms. The 24 captured decode intervals include eight unmatched observations excluded from these medians. These timestamps are taken by the host.

## 真实整图复核

512 词元四次整图使用同一请求。QSA 保留输入减少 652,608,000 字节上传，单尾等少了 11,220 次等待。前三次采样相同，改用 302 发 GDN 后第六个词开始分叉。四组均未通过严格检索。更长可见范围仍有 CPU 回退。双域输出头的 8 对匹配位置节省时间中位数为 4.973 毫秒。该数据限定在完整输出头调用，未据此推算整模型加速比。

## Batch-state reuse

The two runs m43q512lptoken and m43q512lpbatch share one owner build, the same 302 commands per GDN row and four CPU threads. Each layer checks the full history and recurrent state against its last successful publication. Both runs hit 210 times in decode. Enabling multirow checks produced 272 and 208 additional matches across the two domains. It avoided 1,053,818,880 bytes of uploads across the 16 batch boundaries. The first prompt batch had no hits. Full readback, 431,704 device submissions, waits, panel geometry and the eight sampled IDs matched. Prefill changed from 2.367 to 2.375 tok/s in this pair. Strict retrieval failed in both runs. See [the opt-in overlay](../native/ppcache/README.md).

跨批状态复用要求同层、同代、历史与递推状态的全部字节相同。在一次 512 词元对照里，前填额外命中 480 次，省下约 1.05 GB 上传。两个版本都保留了完整回读与原始精度检查。当前样本只证明传输减少。
