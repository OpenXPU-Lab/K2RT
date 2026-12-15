# MAIN41 · local Qwen4Exp on KL1

The model-specific example is a client of K2RT. A single Linux llama-server owns the graph. A custom ggml node sends the live router’s eight IDs, normalized coefficients and FP32 row into the native v1 entry point. One owner keeps both PDs, 36 pools, 12 kernel bindings, workspaces, constants and all expert banks alive. The engine never calls a remote interpreter for inference. Strata provides the local OpenAI-compatible streaming API. The Python adapter handles service management, chat transport and token accounting. It does no tensor arithmetic.

The current deployment uses a 22/18 capacity split on one K200. Only the routed Top8 computation on IQ3_S layers 7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39 is offloaded. The other 23 routed layers, routers, shared experts, attention, GDN, HC, indexer, head, embedding, recurrent state and KV stay in llama.cpp on CPU. Cached tensors in the capacity plan can still have CPU consumers. The last layer needs only selected output rows. The two PDs execute successive parts of one sequence. No peer copy or concurrent speedup is assumed.

### Reproduce on Linux

Use absolute paths on a trusted local system. The repository ships source and identity manifests only. Device operation requires access to the approved XRE, K2RT owner, matching KL1 images, model files and the site's exclusive device controller. No service or driver installation is performed.

1. Build the patched engine and SSE ledger together following [llama](llama/README.md). Use one engine directory for both arms. Skip the separate SSE patch step in [Strata](strata/README.md) when using this combined build. Install the pinned Strata frontend and its Python dependencies. Set `BIN` to the engine's build/bin.
2. Verify the original [GGUF and PLE](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed). Use immutable inputs. Re-verify after changing any backing store. Allocate a private, empty cache directory on local NVMe. `build_cache.py` requires about 8.14 GB plus free space for retirement. It checks each of 829 tensors and builds a read-only file of whole pages. Keep the 17 offloaded layers out of this cache. Leave PLE on demand. In CPU mode those 17 layers still need direct access to the original GGUF.
3. For the hybrid arm follow [native](native/README.md) including the isolated 17-slot ABI build. Do not pass a 17-slot graph to the public 16-slot DSO. Verify the physical mapping, workspace and all image identities for the deployment. The header [k2rt41_op.h](../../include/k2rt41_op.h) defines the borrowed-view contract for new operators. The current fast path calls the existing native provider directly.

```bash
set -euo pipefail
ROOT="$PWD"  # examples/main41
python3 -B strata/pin41.py weights --model "$MODEL" --ple "$PLE" --output "$STATE/weights.json" \
  --model-sha 6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 \
  --ple-sha 7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49
python3 -B strata/pin41.py build --engine "$BIN" --output "$STATE/engine.json"
(cd "$CACHE" && python3 -IB "$ROOT/build_cache.py" "$MODEL")
base=(--engine "$BIN" --upstream "$STRATA" --profile "$STATE/engine.json"
      --model "$MODEL" --ple "$PLE" --weights-receipt "$STATE/weights.json"
      --cache-map "$CACHE/map.txt" --threads 4 --context 256 --startup-timeout 360)
python3 -B strata/local41.py --arm cpu --suite paired --run "$STATE/cpu" "${base[@]}"
layers=7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39
device=(--arm hybrid --rowwise --layers "$layers" --controller-window "$WINDOW"
        --provider "$PRIVATE_ROOT/lib/libk2rt41.so" --provider-config "$CONFIG"
        --native-lib-dir "$PRIVATE_ROOT/lib" --native-lib-dir "$XRE_LIB_DIR")
# Inside one newly granted exclusive window. The window name alone grants no access.
python3 -B strata/local41.py "${device[@]}" --suite paired --run "$STATE/hybrid" "${base[@]}"
python3 -B strata/measure41.py "$STATE/cpu" "$STATE/hybrid" --output "$STATE/paired.json"
```

For interactive use choose a new run directory and replace `--suite paired` with `--suite serve` under the same controller rules. Default API is http://127.0.0.1:18142/v1. Query /v1/models for the served ID. No authentication is configured. Keep both listeners on loopback. For a long-running service use private log storage and supervise disk space. Ensure the exclusive lease covers the whole service lifetime and verify idle queues on retirement.

### Contracts and limitations

* The engine requests the CPU ggml backend. Its custom operator calls the real KL1 provider. Verify native callbacks, successful owner close, and physical queue increments independently. A CPU-only executable cannot count as a hybrid run.
* Rowwise prefill reuses M1 kernels in order. The 52 launches and four checked waits per row include Q8_K encoding, Gate/Up, SwiGLU, grouped Down encoding, Down and ordered weighted reduction. H and encoded views are still inspected at the boundary. Full partial sums, independent CPU recomputation, per-layer process calls and uploads of selected weights are absent. Invalid values or failed submissions stop execution. Do not silently retry on CPU.
* Use `--suite steady` for two distinct longer prompts and a repeat. Use `--suite nodes --cpu-timing` only for operator diagnostics. Timings include thread barriers and fused work. Never mix diagnostic and throughput prices.
* The CPU arm remains an explicit alternative. Sampled IDs can change when Q8_K rounding and reduction order affect later routes. Preserve raw SSE, IDs, resource logs and build identities. Compare TPOT only on matching sampled paths. Allocation of a context window does not validate a full prompt at that length.
* See [measurements and migration decisions](RESULTS.md). The private per-site lock and telemetry controller, weight files, compiled images and SDK are excluded.

[Chinese instructions](README.zh-CN.md)
