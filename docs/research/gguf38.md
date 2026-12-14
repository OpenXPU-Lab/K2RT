# Full-model GGUF comparison on K200

Measured on one physical K200 KL1, PD0 only. PD1 had zero queue increments in every window. The [runner](../../examples/gguf38) keeps the pinned UnagiDojyou graph, Q4 kernels, KV layout and resident owner. The routed version adds host-side selection, placement checks and device KV writer enforcement. The upstream build remains available. No default change or new release is implied.

## Matched measurements

The prompt was `The capital of France is` (six input tokens including BOS). Both models used a context of 256, batch and microbatch 8, six host threads, the standard attention path with flash disabled and greedy generation of 16 tokens. A trial consists of one complete prefill followed by 15 decode calls. Each model ran upstream, routed, routed, upstream. Each process loaded the weights once, warmed up once, cleared KV before each trial and recorded three requests without logits dumps or per-node callbacks. Each column is a separate median over six trials per implementation.

| GGUF | Implementation | Prompt tok/s | Decode tok/s | Prompt ms | Decode ms/step | Prompt + decode ms | Sampled HBM MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama 1.1B Chat | Upstream | 75.92 | 28.25 | 79.03 | 35.39 | 609.94 | 776.25 |
| TinyLlama 1.1B Chat | Routed | 77.81 | 27.35 | 77.16 | 36.60 | 626.22 | 776.25 |
| Llama 2 7B Base | Upstream | 22.25 | 8.07 | 270.15 | 124.03 | 2130.70 | 3969 |
| Llama 2 7B Base | Routed | 21.06 | 7.90 | 284.94 | 126.58 | 2183.62 | 3969 |

The intervals wrap llama_process and logits retrieval, including host scheduling and transfers. Loading, KV clearing, greedy selection, text output and the separate diagnostic replay are outside those intervals. Single-request process wall times from the Python launcher, including initialization, model load, sampling and exit, were 4.024 vs 4.023 s for TinyLlama and 23.172 vs 23.571 s for 7B. The launcher checks the file hash first, so OS file caching is possible. These wall times are individual observations. Device memory was sampled about every 40 ms and may miss transient peaks. No L3 high-water mark was measured.

Routed decode was 3.2% and 2.1% slower in this sample. Timing variation across process starts and the short workload prevent attributing this to a particular check. The benefit here is explicit, verified selection and reuse of the existing resident path. Keep the upstream control for new workloads.

## Numerical and execution evidence

The complete logits of both device arms matched byte for byte at all 16 positions for each model (512,000 FP32 values per model). Independent cold builds reproduced the same logits hashes. The same-weight CPU control matched all 16 greedy choices per model. Its logits differed, as expected with different activation encoding and reduction rules. Relative L2 with CPU as denominator was 0.04480 and 0.04243 respectively, with maximum absolute errors 1.43405 and 0.87737. This checks a shared history on one prompt. It does not establish general model quality. For example, both 7B arms continued with “a city of contrasts” instead of naming Paris.

| Observed per generation | TinyLlama | Llama 2 |
| --- | ---: | ---: |
| Q4 projections in the graph | 2464 | 3584 |
| Community SD GEMM | 151 | 221 |
| K2RT-selected stream / paired projections | 1651 / 662 | 2401 / 962 |
| KV writes on device / legacy host | 704 / 0 | 1024 / 0 |
| KV index D2H bytes | 949872 | 22025472 |
| Normal PD0 queue increment | 18858 | 27358 |

Counts are logical projections and KV writes, distinct from driver tasks. The Q6_K output head, embedding lookup, attention, RoPE and RMS normalization were placed on PD0. The routed scheduler recorded no active GGML CPU compute node. The host still creates masks and indices, validates position and scatter metadata, retrieves logits and samples tokens. The logits alone account for 2,048,000 bytes per generation. Index traffic is a candidate for profiling. There is no proof of host-free execution, multi-PD scaling, or longer-context throughput.

Device windows checked the loaded SDK, driver identity, dual locks, service continuity, all 16 queues and retirement with zero sessions, HBM pages, resets and errors. The [export](gguf38.json) contains the GGUF and binary identities, queue deltas, raw timing pairs, numerical summaries and receipt hashes. The upstream callback can change graph splitting and is used only for diagnostics. The entry windows include both normal and audit processes. Recompute the hot medians with `python3 -IB examples/gguf38/replay.py`. This checks the export without using hardware. To produce fresh observations, use the documented builds and launcher. For hot trials, run each matched runner directly inside an exclusive monitored window with the same model:

```bash
K200_CTX=256 K200_BATCH=8 K200_UBATCH=8 K200_FLASH=0 \
K200_NO_DUMP=1 K200_WARMUP=1 K200_REPEATS=3 GGML_KUNLUN_DIAGNOSTICS=1 \
K2RT_BRIDGE38="$policy" "$prefix/bin/kunlun-llm-smoke" "$model" none 16 unused.bin 0
```

Use policy 0 for the upstream binary and route for the adapter. Pair the prefix and external SDK libraries as in the example. Verify the routed stderr with `python3 -IB examples/gguf38/kvguard/verify_route.py --stderr FILE --sha256 SHA256 --pd 0` using the independently captured hash. Neither the runner nor the replay script grants hardware access.
