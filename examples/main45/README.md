# MAIN45 — dual-PD Q6 output head, HC_POST and Fold43E

[简体中文](README.zh-CN.md) · [MAIN43 baseline](../main43/README.md) · [Request ledger](requests.csv) · [Run ledger](paired.csv) · [Candidate operators and device evidence](operators/README.md)

The example publishes the three changes exercised together in MAIN44 on the pinned Qwen4-35B-A3B GSQ-RCO IQ3_XXS core and matching PLE. The Linux graph retains the original 17 resident IQ3_S layers and CPU route for the remaining operators. The public default stays with the existing examples. The SDKs, runtime libraries, models, configuration receipts and compiled images are supplied separately.

- The resident owner splits the K2048 × N248320 Q6_K vocabulary by N across PD0 and PD1. Each PD encodes the same input, computes N124160, and returns its contiguous half. Thirty-two-bit floats bridge the CPU graph and the provider; the bounded callback is selected for one output row with no LoRA and no training. Unsupported graph shapes follow the existing GGML path. A selected callback aborts on an invalid result or owner failure.
- The GCC 11 AVX2 HC_POST patch accelerates the contiguous F32 identity-mix computation while preserving separate multiply/add rounding. Its original implementation remains the fallback.
- Fold43E changes the resident Gate/Up correction. Down correction, original precision contract and four synchronization boundaries remain the same.

## Build on Linux

Use a local K2RT checkout with this example layered on revision `5ca877095e1203ecff59f405ee0940ad3f22d928`. Prepare the pinned model, separate PLE, Native17, MAIN41 assets, XRE and Strata using the [MAIN43 instructions](../main43/README.md). Build Native17 with [provider17/build.sh](../main41/native/provider17/build.sh). Its 17-argument launch ABI, aperture probe and versioned exports are required.

Supply a local community checkout at `6c71021078922324176dfb38540399474d442a65` and two authorized SDK archives. The Q6 build uses the native x86 XTDK archive, SHA-256 `494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c`. Fold43E uses the KL1 source package under emulation, SHA-256 `ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a`. These archives have separate layouts. The build checks raw image bytes and the padded loader identities.

```bash
example=examples/main45
python3 -IB examples/main43/native/plan43.py --out "$PLAN_ROOT" --main41-assets "$MAIN41_ASSETS"
bash "$example/build_images.sh" "$COMMUNITY_CHECKOUT" "$Q6_SDK" "$FOLD_SDK" "$Q6_OUT" "$FOLD_OUT"
bash "$example/build_provider.sh" "$PROVIDER_ROOT" "$PLAN_ROOT/assets" "$Q6_OUT" "$FOLD_OUT"
bash "$example/graph/build.sh" "$LLAMA_CHECKOUT" "$GRAPH_ROOT"
bash "$example/graph/test.sh" "$GRAPH_ROOT"
```

The graph script exports the pinned llama.cpp revision, replays the MAIN42 patch, verifies both exact Q6 graph preimages and postimages, and verifies `ops.cpp` before and after the HC_POST patch. Use GCC 11 and an AVX2-capable Linux host. Native host compilation and image-pin negative controls run independently with `bash examples/main45/test.sh`. The graph mock covers all 248,320 callback outputs and invalid shape, inactive session, provider error and incomplete output.

## Run the local API

In an authorized exclusive window, verify the 15,537,914,144-byte local core at SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`. Write its absolute path as the first line of `$PROVIDER_ROOT/assets45/model.path`. Build the engine profile and weight receipt using the [MAIN42 instructions](../main42/README.md). Use the graph, provider and CPU library as a set.

```bash
bash examples/main45/serve.sh "$GRAPH_ROOT/build/bin/llama-server" "$STRATA" \
  "$ENGINE_PROFILE" "$WEIGHTS_RECEIPT" "$MODEL" "$PLE" "$PROVIDER_ROOT" \
  "$XRE_LIB_DIR" "$WINDOW" "$NEW_RUN"
```

The API binds to loopback port 23063. Stop through the window owner and verify allocations, all 16 queues and both PDs before handing back the card. Keep a separate MAIN43 tree for rollback.

## Measured scope

In the five deterministic single-request samples, MAIN43 control D measured 4.536 decode tok/s and 3.312 full-request tok/s. The combined arm measured 5.272 and 3.739 respectively. All five prompt token sequences matched across arms. The combined arm closed all queues after 403,304 launches and 45,398 waits. The head added approximately 304.375 MiB of sampled HBM per PD in this run. The isolated full-vocabulary Q6 comparison measured CPU 26.437 ms and dual-PD 5.468 ms. The K200 result matched the community arithmetic and differed from GGML at relative L2 2.392e-7. Wait intervals include device work. The ledger repeats process-wide fields across suites. Five greedy prompts establish only the sampled sequences and do not qualify other checkpoints, long-context behavior or stochastic sampling.

The Q6 sources in `kernels/` retain the community MIT license in [LICENSE.upstream](LICENSE.upstream). [THIRD_PARTY.md](THIRD_PARTY.md) identifies the external toolchains. K2RT sources use the repository license. The extension builds against the already attributed GGML components from MAIN42/43.

## MAIN45 whole-model regression

[15-request ledger](regression.json). On the same Linux K200 host with four CPU threads, the MAIN43 full reference and the combined candidate returned identical greedy token IDs for all 15 matched requests. The same four strict retrieval checks at 128 and 512 tokens failed on both builds. Keep prefix reuse off in service. These are separate sessions with prefix reuse enabled for this regression, so cache temperatures can differ.

The four continuous English and Chinese runs of 128 and 256 tokens each reached 4.621 and 5.451 decode tokens/s in aggregate for reference and candidate respectively. Across all requests the candidate reached 11.823 computed prompt tokens/s, 5.384 decode tokens/s and 3.449 sampled tokens/s including prefill. Rates divide summed counts by the corresponding summed durations. For decode, count intervals after the first token. The candidate logged 36,343 routed rows and 983 dual-domain head calls. Physical queues closed at 1,312,280 submissions and 147,338 waits. This test qualifies the recorded inference path only. Long-context correctness remains open.
