# MAIN42 · Linux Qwen4Exp service

[简体中文](README.zh-CN.md) · [Fallback and external dependencies](../main41/README.md)

[Measured runs and limitations](RESULTS.md) · [Per-layer weight reuse](../main41/native/README.main42.wsd.md) · [Q4 control](../../tensor/kl1_dense_m1/w13/README.md)

Strata and llama-server run on the K200 host. A single persistent runtime owns both physical domains. The engine passes each live Top8 route directly to the v1 callback. Only the selected routed experts execute on KL1. Router, shared experts, embeddings, PLE, GDN, attention, recurrent state, HC, logits and other routed layers execute on CPU. An invalid device call fails the request. There is no transparent CPU retry. Windows can disconnect after deployment.

| Build | Device scope | Waits per Top8 row |
|---|---|---|
| MAIN41 | 17 IQ3_S layers | 4 |
| MAIN42 recovery | Same 17 with checked Q8_K zero-code handling | 4 |
| MAIN42 pure-layer experiment | Same 17 plus IQ2_S layers 3 and 28, IQ3_XXS layer 37 | 4 on the original set and 1 on each added layer |

The extra banks keep the original allocation sizes, including split Gate/Up handles. Each device call in these three profiles submits 52 launches. The 20-layer experiment has its own plan and shared object. It remains opt-in given the cost of the extra layers. The [Dense candidates](../../tensor/kl1_dense_m1/MAIN42.md) remain available for development. The measured Q5_K slice was faster on CPU. No price for an entire layer or another precision contract follows from that slice.

## Deploy

Use the pinned upstream versions and host dependencies in [MAIN41](../main41/README.md), then build [this engine](graph/README.md) with its SSE patch. Use the [native build](../main41/native/README.main42.md) for the recovery or pure-layer plan. Use `--layers 3 28 37` at plan creation to reproduce the latter. The native build needs approved SDK components, device identities, image inputs, and the original GGUF and PLE. None ship in this repository. Pin the **new** engine and the original weights with `strata/pin41.py`, prepare the baseline cache map as in MAIN41, and use the corresponding absolute paths below. The Linux operator retains the exclusive lease until the owner drains and both domains retire.

```bash
# Working directory examples/main42, bash. Each run needs a fresh directory.
base=(--engine "$BIN" --upstream "$STRATA" --profile "$STATE/engine.json"
      --model "$MODEL" --ple "$PLE" --weights-receipt "$STATE/weights.json"
      --cache-map "$CACHE/map.txt" --threads 4 --context 8192 --startup-timeout 360)
layers=7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39
device=(--arm hybrid --rowwise --layers "$layers" --controller-window "$WINDOW"
        --provider "$PRIVATE_ROOT/lib/libk2rt42-recovery.so" --provider-config "$CONFIG"
        --native-lib-dir "$PRIVATE_ROOT/lib" --native-lib-dir "$XRE_LIB_DIR")
python3 -B strata/local41.py "${base[@]}" "${device[@]}" --suite serve \
    --engine-port 23062 --api-port 23063 --run "$STATE/service"
```

Use `--arm cpu` instead of the device array for a separate CPU service. For the three additional pure layers use the matching `libk2rt42.so` with the 20-layer plan, append `,3,28,37` to the layer list and pass `--layer-types 3:iq2_s,28:iq2_s,37:iq3_xxs`. Do not enable the recovery switch in that build. Use a fresh process for each arm. Stop the foreground launcher with SIGTERM and verify the retirement records and physical queues before another run. The site-specific controller, secrets and remote deployment are outside the package.

```bash
curl -s http://127.0.0.1:23063/v1/models
# Set MODEL_ID to the advertised id.
curl -N http://127.0.0.1:23063/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of Japan?\"}],\"stream\":true,\"max_tokens\":32,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
```

## Validate

Follow [the suite and replay instructions](strata/README.md). An 8192-slot allocation alone says nothing about a prompt of that length. Use `--profile42 --route-hist` in a diagnostic run only. Query aggregates with `graph/profile-report.py`. Reuse a prefix only on a separately labeled arm. The Q8_K device path processes individual rows even when llama.cpp batches input. The [grouping planner](graph/README.md) measures opportunities for other contracts. The optional page overlay is a local cache, independent of device placement.

Run `bash tools/verify_public.sh` from the repository root for host tests. Device measurements require separate authorization and actual hardware. The public source checks cover arithmetic guards, physical bank boundaries, ABI plans, trace parsing and replay. They cannot establish device throughput.

## WSD weight reuse on Linux

Build the separate [17-layer WSD library](../main41/native/README.main42.wsd.md). Use the recovery configuration with `libk2rt42-wsd.so`, a new empty run directory, `--context 4096` and `--reuse-prefix` for the E profile. A matched expert saves two decode launches. The four waits remain. This reuses decoded weights independently of the text prefix. The D control kept the recovery library with the same context, prefix policy and page map.

The commands below recreate the D/E local embedding overlay from the repository's `examples/main42` directory. Keep the original page map and its files. Set `--cache-map` to the new `$STATE/local/map.txt` for both experiments. These ranges apply only to the verified model in the manifest.

```bash
python3 -c 'import json,sys; json.dump(list(range(110592,126976)),sys.stdout)' > "$STATE/ids.json"
python3 -IB graph/token-overlay.py --model "$MODEL" --base-map "$CACHE/map.txt" \
    --ids "$STATE/ids.json" --head-rows 16384 --max-mib 129 --output "$STATE/local"
```
