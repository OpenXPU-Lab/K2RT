# Which providers took over the graph?

This experiment used one K200 card and the public v0.8.0-rc.1 implementation as the control. All performance comparisons below are limited to this system and workload. A single application target used the normal two-domain placement planner. Host orchestration, weight preparation and greedy token selection remain visible.

## Transformer execution

The 42-layer, 2B-parameter full network used a fixed 28-ID input and generated six IDs. We timed three requests per process after weight upload, including all six submitted graphs, transfers, terminal output reads and greedy selection. Prefill produces the first token. Decode throughput counts the five subsequent tokens. The 130,560 last-row FP32 logits of each call were independently reloaded and compared as raw words with the current control. The additional FP64 check covers the same row. Startup, weight packing, validation and output archival are outside the reported request interval.

| Initial run | Matrix product implementation for decode | Prefill ms | Decode tok/s | Request ms | Useful / issued INT8 products |
|---|---|---:|---:|---:|---:|
| lm2 | Original unit-scale XDNN | 298.59 | 14.89 | 634.88 | 9.375% |
| lm3 | Three-row serial issuer | 303.99 | 8.39 | 900.26 | 30.57% |
| lm4 | Eight roles, two tiles | 295.23 | 13.85 | 656.35 | 30.57% |
| lm5 | Two active DMA and DS ports, XDNN for three folds | 293.22 | 15.86 | 608.75 | 30.57% |
| lm6 | Two ports plus diagonal depth products | 298.31 | 15.59 | 619.25 | 100% |

All 90 materialized rows in this sweep were bit-identical to the corresponding control rows. The maximum relative L2 error against FP64 was 0.000552 and the ordered top five matched on all rows. These are fixed short greedy sequences. They provide no long-context or multi-request equivalence guarantee.

The input file uses Q8_0. The host calculates RoPE coefficients and selects tokens. No automatic CPU operator fallback was enabled. The resident representation still uses three signed INT8 planes and nine scaled terms, with **7,032,446,336 bytes** of payload uploaded in each process. This retains the existing approximation. It does not provide direct block-scaled Q8_0 execution. A host preparation pass changes weight layout before execution. The prefill matrix implementation remains XDNN.

During each decode step, 172 of 256 original matrix products have one K partition. For these, the [compiler](../../compiler/v04/mac14.py) keeps the existing encoder, input buffers, scales and reduction. The [two-port implementation](../../tensor/kl1_mac14/product_dual.xpu) uses paired DMA and shuffle roles, double-buffered panel storage, MAC, EW, reorder and writeback. It reads the same W bytes as the original path. Only the three active rows are computed. Five forward/reverse hot pairs per shape and domain were timed after warmup. The [policy](../../compiler/v04/mac14_policy.py) requires a win of more than 2% in both orders with checked output and matching image identities. The two-port implementation won on both domains at K=2048 and physical widths 6144, 7680, 18432 and 97920. Unmeasured geometries retain their original products in calibrated mode.

The other 84 products have three depth partitions. The [diagonal path](../../compiler/v04/mac14_fold.py) reads matching K partitions with strided DMA and stores compact partials. The associated CL reduction preserves the plane coefficients, reduction order and FP32 boundaries. It eliminates the remaining 32-row products for this decode graph. The resulting 100% describes useful scalar products divided by explicit matrix geometry. It excludes library-internal padding, bandwidth, utilization, latency, epilogues and every non-matrix operation. The decoder still executes 1,484 launches and 255 waits per step.

### Same-window crossover

The follow-up used the same provider library and verified its executable mapping in every process. We ran A, B, C, D, D, C, B, A on the same board. Each phase had three requests. The combined columns use the median of six elapsed times per arm. Decode is five divided by the median interval in seconds.

| Decode products | Forward / reverse tok/s | Combined tok/s | First token ms | Request ms | Bridge bytes per decode |
|---|---:|---:|---:|---:|---:|
| A · XDNN | 13.984 / 13.967 | 13.978 | 298.85 | 656.65 | 2,849,792 |
| B · 172 two-port MAC, 84 XDNN | 14.740 / 15.164 | 14.962 | 298.03 | 632.89 | 2,849,792 |
| C · 172 two-port and 84 diagonal MAC | 15.361 / 16.126 | 15.725 | 298.83 | 617.52 | 2,849,792 |
| D · B with direct terminal reads | 15.397 / 14.836 | 15.107 | 298.21 | 629.71 | 2,588,672 |

C replaced all 256 decode matrix products, 170 on PD0 and 86 on PD1. It improved decode by **12.49%** over A and reduced request time by **5.96%**. Prefill changed by less than 1 ms. All 144 full output rows matched the control bit for bit and matched the ordered FP64 top five. Each process issued 20,808 and 6,156 physical tasks on the two domains respectively. The planner reserved 4,343,857,152 and 2,842,951,680 page-rounded buffer bytes per arm. Those amounts exclude vendor runtime overhead.

The sampled HBM peaks were 4,413,063,168 / 2,910,584,832 bytes for A and 4,413,456,384 / 2,910,978,048 for C. The measured difference was 393,216 bytes per domain. C took 26.77 s in each full worker process including startup, input validation, packing, upload, all three requests and result archival. A took 27.83 and 25.27 s. The measured benefit applies to resident requests. The process timings do not show a repeatable cold-start improvement.

The nine-term graph still presents 6,747,586,560 logical weight bytes per decode. Forward and reverse median wait intervals fell from 57.95 and 57.88 ms to 53.60 and 51.39 ms. Launch time fell from 5.59 and 5.46 ms to 3.64 and 4.42 ms. The host can wait for ongoing computation, so these clocks do not identify idle device time. The same activation encoding, expanded representation, cross-domain dependencies and reduction work remain. Eliminating nominal arithmetic alone cannot close those gaps.

D removed 261,120 bytes from each direction of the host bridge at every decode step. Its speed ordering against B reversed in the second half. Treat the copy reduction as established and the latency effect as uncertain. The control also varies across windows. The within-window timings carry more weight than absolute peaks in the initial sweep.

A second window tested C alone against C with direct terminal reads in A/B/B/A order. The original C command hashes and library were unchanged. The additional 72 rows matched the control and the FP64 top-five order. Combining the two changes reduced the same 261,120 bytes per direction. Forward and reverse decode were 15.483 / 15.265 tok/s without terminal slicing and 15.583 / 15.452 with it. Combined decode moved from 15.382 to 15.497 tok/s, and request time from 623.63 to 621.09 ms. A 0.74% throughput difference across six samples per arm is too small to justify a general scheduling preference.

## Other execution boundaries

- [vLLM comparison](vllm14.md) uses actual online requests against the old ABI and a K2RT implementation loaded in its place. This mixed CPU and accelerator configuration offloads FC and gated MLP on PD1.
- [W53 and SD1.5](sd14.md) compare seven full image runs. The K2RT W53 path preserves the historical image and all intermediate artifacts in this fixture. XDNN differs starting at the first latent update.
- [Community FlashAttention](flash14.md) chains four original device images and an optional resident residual consumer. Its D64 contract differs from the Transformer fixture.
- [Community Q4](q414.md) uses a separately versioned adapter and externally built device images. The CL and SD providers have distinct activation contracts. The real weight sample is a re-quantized slice.
- [Direct SSE](sse14.md) covers a temporary driver and measured completion evidence. All network runs here retain the established host bridge. The original driver was restored.

## Reproduction

Use a Linux host with a compatible SDK, reviewed images, grants, the same reference inputs and exclusive access to the card. Preserve a separate build directory for each variant in [the kernel instructions](../../tensor/kl1_mac14/README.md). The [v0.8 workload command](scale13.md) defines the common input, flags and launch budget. Keep the same flags and a new output directory for every run. Build the mixed provider with the existing Rust owner, then supply its measured digest to the runner. Enable the resident SDNN and CL combination explicitly.

```sh
export K2RT_ENABLE_SDNN_BIND=1
sh backends/kl1/v04/build_matrix.sh "$sdk" "$rust_lib" "$out"
export K2RT_V04_ENABLE_SDNN=1 K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_MIXED_ENGINES=1
provider="$out/libk2rt-v04-native.so"
provider_sha=$(sha256sum "$provider" | cut -d ' ' -f1)
xdnn_sha=$(sha256sum "$sdk/xdnn/so/libxpuapi.so" | cut -d ' ' -f1)
```

Add the following arguments to the v0.8 workload command for the calibrated two-port comparison. The supplied [timing file](mac14-profile.json) reproduces the selection observed on the tested board. Collect fresh timings for performance decisions on any other installation.

```sh
--mac14 "$serial_build" --mac14-pipe "$pipe_build" --mac14-batch "$batch_build" \
--mac14-dual "$dual_build" --mac14-profile docs/research/mac14-profile.json \
--xdnn-sha256 "$xdnn_sha"
```

For the diagonal comparison add `--mac14-fold "$fold_build"`. Use `--sharded-output` on either the two-port or diagonal arm to request terminal split readback. The original flags without any MAC14 arguments keep the v0.8 path. Each arm remains opt-in. Calibrating the one-fold product alone cannot determine the best complete graph.

```sh
python3 -IB tools/replay_provider14.py
python3 -B -m unittest compiler.v04.test_mac14 compiler.v04.test_mac14_pipe \
    compiler.v04.test_mac14_policy compiler.v04.test_mac14_fold compiler.v04.test_sharded_output
python3 -B -m examples.kl1_v04.check_logits "$fp64" "$control" "$candidate"
```

The [public measurements](provider14.json) contain per-run timing samples, matrix geometries, selected tokens and hashes. The offline replay checks these summaries. Recomputing numerical error requires the original logits and independently obtained reference files.
