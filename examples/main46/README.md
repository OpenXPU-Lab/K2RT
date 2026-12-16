# MAIN46 | Grouped prefill and KL1 native operators

[Full graph experiments, native scheduling and verification](unified/README.md) cover the subsequent research builds. The configuration below remains the rollback profile.

[简体中文](README.zh-CN.md) · [Model counters](model.json) · [Earlier run](warm.json) · [MAIN45 rollback](../main45/README.md)

## Running configuration

The Linux Strata example uses the pinned Qwen4-35B-A3B GSQ-RCO IQ3_XXS GGUF and matching PLE. The graph passes actual router IDs, coefficients and activations in a batch. The resident owner groups **four occurrences of the same expert** across at most eight rows. Each group executes gather, MAC43, FoldM4 and scatter for both projections. Singletons and tails use the original M1 path. The ordered weighted reduction preserves router order. [Row ABI and tests](native/README.md) cover failure in the second tile, activation repairs and withholding partial output.

The device path covers 17 IQ3_S layers and the dual-PD Q6_K vocabulary projection. GDN, QSA, router, shared experts, remaining 23 routed layers and HC including AVX2 POST stay on CPU here. The component tests below have independent execution boundaries. Eight input rows can contain two groups of four. No M8 matrix instruction is claimed.

## Rebuild and run

Use separate fresh directories, a Linux AVX2 host and the [MAIN45 build prerequisites](../main45/README.md). Build its Native17 provider, loaders and assets in a **new** provider root. Leave the deployed MAIN45 root intact. Use the verified community checkout and authorized SDK archives described there. Use the KL1 toolkit accepted by tools/kl1/build_kernel.sh for the four grouped programs. The graph build checks llama.cpp revision 0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4. Set model.path to the verified absolute local GGUF path as in MAIN45. Generate the profile and weights receipt for the new engine and matching libraries.

```bash
set -euo pipefail
m=examples/main46
bash "$m/test.sh"                              # host only
bash "$m/graph/build.sh" "$LLAMA_CHECKOUT" "$GRAPH_ROOT"
bash "$m/native/build_images.sh" "$PWD" "$SDK_TGZ" "$IMAGES"
bash "$m/native/build.sh" "$PWD" "$PROVIDER_ROOT/lib/libk2rt-v04-native17.so" \
    "$IMAGES/loaders" "$OUT"
test ! -e "$PROVIDER_ROOT/assets46"
test ! -e "$PROVIDER_ROOT/lib/libk2rt46.so"
cp -a "$PROVIDER_ROOT/assets45" "$PROVIDER_ROOT/assets46"
cp "$OUT"/assets/*.bin "$PROVIDER_ROOT/assets46/"
install -m 755 "$OUT/libk2rt46.so" "$PROVIDER_ROOT/lib/"
# Only inside an exclusive, healthy controller window
bash "$m/serve.sh" "$GRAPH_ROOT/build/bin/llama-server" "$STRATA" \
  "$ENGINE_PROFILE" "$WEIGHTS_RECEIPT" "$MODEL" "$PLE" "$PROVIDER_ROOT" \
  "$XRE_LIB_DIR" "$WINDOW" "$NEW_RUN"
```

Use loopback port 23063 for this example. Retire the service via the controller, confirm both domains and all queues are idle, then switch the engine, provider, assets and profile together for rollback. No SDK, driver, model, service credentials or compiled image is distributed here. Keep the community license files alongside derived code.

## Evidence and limits

Five requests, 301 computed prompt tokens, 376 sampled IDs and 371 decode intervals. Rates are ratios of totals. The three windows have different host cache histories. They do not isolate a speedup.

| Window | Prefill tok/s | Decode tok/s | Request tok/s | Launches | Waits |
|---|---:|---:|---:|---:|---:|
| MAIN45 historical | 9.990 | 5.272 | 3.739 | 403304 | 45398 |
| MAIN46 earlier unified provider | 10.313 | 5.238 | 3.758 | 382840 | 28950 |
| MAIN46 owned Q6 staging after host reboot | 10.426 | 4.959 | 3.624 | 382840 | 28950 |

Both MAIN46 runs matched all five MAIN45 sampled sequences. Each had 2558 actual M4 groups, 11161 expert-layer rows and 377 vocabulary calls. Sampled HBM peaks were 3134849024 and 5431230464 bytes. Host traffic remained 98354752 bytes up and 1052341056 down in the measured hot path. [verify.py](verify.py) recomputes rates, per-request equality, traffic and command counts. [Prefix checks](quality/prefix46.json) show identical IDs with reuse on and off at 128 and 512. All four answers returned both codes in order but failed strict formatting. This does not establish general retrieval or long-context quality.

## System boundaries

- [Weight API](../../native/kl1/native_weight.h) describes layout, activation arithmetic, planes, alignment, sharding, reversibility and owner-supplied hashes. The integrated owner uses it to pack IQ3_S WSD and Q6_K shards. [StreamBatch](../../native/kl1/stream_batch.h) tracks work per domain, preserves the first failure and drains affected domains. Submission is asynchronous within an ordered stage. Cross-engine overlap has not been measured.
- [GDN plans](operators/w5/plan.py) and the [optional Q4_K Out path](operators/w13_out/README.md) select actual front/back pairs. The three arenas hold weights, alternating history/state and shared scratch. [Transactions](operators/txn/README.md) publish the next state only on successful completion. The 30-layer plan check covers both domains and both parities on the host. [IQ4_XS](operators/iq4ew/) selection is scoped to measured layouts and contracts.
- [Shared experts](operators/shared/) and [HC](operators/hc/) have L1 device diagnostics. HC consumes pre-normalized input and retains the residual for host POST. [QSA](operators/qsa/) has host tests only.
- The experimental Q5_K E1 fused kernel failed with wait status 714. It was quarantined and excluded. The controller stopped work and recovered the host before further testing. No fault PC was available. An observed alignment discrepancy is inconclusive. The verified Q5_K path still materializes partial sums. Never retry failed stateful work inside the same generation.


## Recurrent device evidence

[Precision ledger](operators/middle/precision-ledger.json) and [scope](operators/middle/PRECISION.md).
One representative layer per distinct projection pair ran three consecutive
positions. Real captured inputs drive each layer independently. Each step
threads the prior convolution history and recurrent state through a complete
GDN layer with a single tail wait. Across 30 steps, all 61,440 output words,
737,280 history words and 15,728,640 recurrent words matched the respective
reference for that contract. Peak relative L2 against the original GGML
layer outputs was 1.585e-6. This comparison permits rounding differences in
intermediate normalization. Seven layers have signed passes. The other
three have successful worker receipts and corrected independent replay,
with the original A2 host-verifier HOLD retained. A rejected earlier
attempt is excluded. See [serial placement](operators/txn/README.md#serial-arena-placement)
for the separate 30-layer host integration check.

[Service quality probes](quality/README.md#main46-live-service-probes) cover the 4032-token request, exact response failures and the record-order ablation.
