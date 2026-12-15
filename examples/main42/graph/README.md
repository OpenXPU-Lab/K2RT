# MAIN42 llama.cpp graph

This source patch extends the [MAIN41 example](../../main41/README.md) at llama.cpp revision `0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4` (b13326). It uses the existing `k2rt41_open_v1`, `k2rt41_top8_v1` and `k2rt41_close_v1` callbacks, native sampled-token SSE and MAIN41 cache-map format. The same two engine libraries can be used in the CPU and hybrid arms. Use the MAIN41 owner and explicit device authorization for any live native run.

## Rebuild and verify on Linux

The checkout must contain the original Git object at the pinned revision. The build uses a fresh archive of that revision. CMake, Ninja, Python 3, Git and a GCC toolchain capable of x86-64 AVX2 are required. The patch and its input and output files are checked before compilation. The optional source-only `--sse-patcher` argument below checks the exact existing native SSE transform. `build.sh` always enables that transform.

```bash
python3 -IB check.py --source "$LLAMA_CHECKOUT" --sse-patcher apply_server_patch.py
BUILD_JOBS=4 bash build.sh "$LLAMA_CHECKOUT" "$NEW_BUILD"
bash verify.sh "$LLAMA_CHECKOUT" "$NEW_BUILD/build/bin" "$NEW_REPORT"
```

`verify.sh` uses synthetic tensor rows and an in-process CPU mock for the v1 ABI. It checks profiling transparency, separate token and PLE evidence, exact stride-aware Top8 histograms, parity between four serial M1 calls and one four-row graph, invalid type opt-ins, a shared overlay boundary, and packing plans. The built pair is `libllama.so.1` and `libggml-cpu.so.1`. Use the remaining libraries, server and token protocol from the same pinned build family. If overlaying the two libraries onto MAIN41, use a new directory and put it before the original engine directory in `LD_LIBRARY_PATH`.

Patches and helper sources use the terms in [LICENSE](LICENSE). The original llama.cpp text is covered by [LICENSE.llama.cpp](LICENSE.llama.cpp).

## Existing and additional routed layers

The original 17 IQ3_S layers and MAIN41 options are retained. `K2RT41_ROWWISE=1` enables the same ordered per-row callbacks. Additional pure layers require a compatible resident provider and explicit opt-in. The allowed pairs are `3:iq2_s`, `28:iq2_s` and `37:iq3_xxs`. Each pair must also appear in `K2RT41_LAYERS`. A deployment may select any subset supported by its provider.

```bash
export K2RT41_ROWWISE=1
export K2RT41_LAYERS=3,7,15,16,19,20,21,23,24,25,27,28,29,30,31,32,36,37,38,39
export K2RT42_LAYER_TYPES=3:iq2_s,28:iq2_s,37:iq3_xxs
```

For those extra layers the engine checks the exact family independently for Gate, Up and Down, alongside the original model, shape, routing and host-residency checks. Every row's finite X values must be zero or have magnitude in `[2^-40, 2^64]`. The compatible provider validates its intermediate Down input and retires on failure. The engine requires the standard finite 2048-value result from the provider. Existing MAIN41 runs can leave `K2RT42_LAYER_TYPES` unset.

## Profile a separate diagnostic run

```bash
export K2RT42_PROFILE=1
export K2RT42_ROUTE_HIST=1   # optional, requires profiling
python3 -IB profile-report.py "$SERVER_LOG" > "$REPORT/graph-profile.json"
```

The CPU worker records elapsed time around existing work and barriers. It accumulates by `(graph, layer, op)` and writes the aggregates after the graph. Each fused group is assigned to its first operation and reports the number of subsequent fused operations. Unnamed or non-layer buckets use layer `-1`. Custom callbacks appear as `CUSTOM`, while their independent ABI durations remain in the MAIN41 callback records. Use `K2RT42_STEP_LOG=1` alone to keep only the microbatch boundaries. These report requested output-row count and graph submission duration. Preserve the existing SSE output as the sampled-token ledger.

Token and PLE gathers report separate rows, logical bytes, wall time and Linux process-wide minor and major fault deltas. The latter include work on all CPU workers during the measured interval. They measure page faults during the gather, with no direct disk byte or device-time attribution. Expert histograms count Top8 slots by expert per CPU graph and layer, with explicit rejection counts. The summarizer checks that eight hits were observed per valid row. It links CPU graph records to a step when that step is the only open one in the log. Use a single serving slot for direct comparisons. Keep these diagnostics separate from ordinary throughput measurements with profiling off.

## Diagnose token-embedding fetches

Qwen4Exp's `model.input_embed` is the gather from `token_embd.weight`. PLE has its own gather and prefetch path. The pinned BF16 token table is 2048 by 248320, or 1,017,118,720 bytes. The lower-cost experiment is `K2RT42_EMBED_ADVICE=1`, which invokes the existing page advice for the actual token rows before normal input construction, capped at 128 requested rows and 1 MiB of logical weight bytes per microbatch. Compare otherwise identical requests with the advice off and on. Include `input_us` along with each embedding gather, since page waits can move into the input phase.

For a bounded local NVMe overlay, provide a private list of token IDs drawn from an earlier diagnostic cohort, an explicit prefix, or both. The program validates the pinned full token-tensor hash before materialization. It copies full pages, verifies the new backing bytes, retains coverage already present in the MAIN41 map, and reserves at least 2 GiB of free space. The maximum is 256 MiB of page-expanded requests and 256 new extents. The original model and existing map remain read-only.

```bash
python3 -IB token-overlay.py --model "$MODEL" --base-map "$CACHE/map.txt" \
    --ids "$STATE/token-ids.json" --max-mib 64 --output "$NVME/new-token-overlay"
export K2RT41_CACHE="$NVME/new-token-overlay/map.txt"
```

`token-ids.json` is an array of integer IDs. `--head-rows` sets an optional prefix length. Compare the original and new maps under the same loader policy. Use a separate held-out prompt set to assess reuse. The overlay receipt records the selected-ID digest, new page bytes, extent hashes and the combined map hash.

## Prefill planning

Given an ordered Top8 ID matrix captured for one layer and one microbatch, the pure planner groups work by expert and retains each original `(row, slot)` for scatter and ordered per-row weighting.

```bash
python3 -IB prefill-plan.py routes.json --quant iq3_s --arithmetic raw_f32_ordered \
    --stage down --shape 512 2048
```

The existing true M4 component applies to same-expert original-compressed IQ2_S or IQ3_S Down projections with ordered FP32 arithmetic and `(K,N)=(512,2048)`. The planner proposes these four-row groups with single-row tails only for that scope. It records the tightly packed FP32 X and Y row strides and maximum per-group view sizes. Reuse requires the same owner and a completed consumer, with each view aligned to 256 bytes. Q8_K, IQ3_XXS and Gate/Up remain single-row plans. Histogram coverage `sum(floor(expert_hits/4))` is a shape-specific bound for grouping within one graph, before gather, ownership, dispatch and scatter costs. The planner creates no launches and makes no latency claim.
