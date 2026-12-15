# MAIN43 · Resident IQ3_S experts on KL1

[简体中文](README.zh-CN.md) · [Build](native/README.md) · [Measurement ledger](results.json) · [MAIN42 fallback](../main42/README.md)

The 17-layer Qwen4 example uses the K2RT native session, llama.cpp graph and local Strata frontend from MAIN42. One Linux host runs all computation. Windows is unnecessary for inference. This example is pinned to the tested core GGUF and the matching external PLE file. It does not imply support for arbitrary IQ checkpoints.

## What resides on the card

The old 17-layer owner uploaded 829 tensors (8,140,485,120 bytes) used by the CPU graph from its own mappings. The deployed provider SHA, mapped files, startup counters and graph arguments were checked. Removing the device copies passed a seven-request comparison. This removal applies only to the 17-layer plan. The older 20-layer graph uses nine of these tensors in three additional device layers.

* `slim` uploads only 51 compressed expert tensors and constants, retaining eight decoded slots per layer.
* `full` converts IQ3_S at startup, one expert at a time, from 110 bytes per 256 weights into 128 W bytes, 16 S bytes and two D bytes. The host reads GGUF order and writes Gate and Up into their paired planes. There is no lossy re-quantization. The 4,352 experts use 7,807,696,896 bytes. Startup hashes cover all 34 packed banks. The output identity check compares host packing with an independent reference. It is not a full HBM readback.
* The first six selected layers run on PD0, eleven on PD1. A workspace fills the 26 MiB tail before PD1's tenth bank. Allocation addresses and the low 32-bit aperture are checked at startup. Each routed row runs 36 commands and four waits. Q8_K range checks, tiny-value recovery, intermediate validation, ordered accumulation and owner shutdown checks remain enabled.
* The other 23 routed layers, shared experts, attention, dense operators and state management stay on the CPU. GPU-style parallel execution across both PDs is not claimed. The M4 grouping source is a host experiment. The tested device graph processes prefill rows individually.

## Build and run

Use the [MAIN42 preparation instructions](../main42/README.md) for the graph, Strata, provider17, images and verified files. Follow [the two provider builds](native/README.md). Set `CONFIG` to a file **inside** the staged assets directory containing the absolute local core path on its first line. Verify the local core SHA-256 is `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`. PLE remains a separate argument. The tested Linux copy reads all token embeddings from the local core. Omit the old cache map. Keep the old provider, original GGUF, map and receipt intact for rollback.

From the repository root in an independently authorized exclusive device window, using the same prepared environment and a new output directory:

```bash
layers=7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39
python3 -B examples/main42/strata/local41.py --engine "$BIN" --upstream "$STRATA" \
  --profile "$STATE/engine.json" --model "$MODEL" --ple "$PLE" \
  --weights-receipt "$STATE/weights.json" --threads 4 --context 4096 --startup-timeout 360 \
  --arm hybrid --rowwise --layers "$layers" --controller-window "$WINDOW" \
  --provider "$PROVIDER_ROOT/lib/libk2rt43-full.so" --provider-config "$CONFIG" \
  --native-lib-dir "$PROVIDER_ROOT/lib" --native-lib-dir "$XRE_LIB_DIR" \
  --suite serve --engine-port 23062 --api-port 23063 --run "$STATE/main43-service"
curl -s http://127.0.0.1:23063/v1/models
```

Run the curl command from another terminal. The API is loopback only. Use the streaming request in the MAIN42 instructions. Stop via the host owner and verify process, allocation and queue closure before switching providers. Site orchestration, models, proprietary software and private receipts are excluded. For the benchmark replace `--suite serve` with `--suite combined --combined-suites steady multi ladder sustain --ladder-targets 128 512 --ladder-max-new 32 --sustain-limits 128 256 --reuse-prefix`. The service defaults to prefix reuse off.

## Evidence

Run `python3 -IB examples/main43/verify.py` and `sh examples/main43/native/tests/run.sh`. The first recomputes rates, token identities and queue totals from the published summaries. The second tests plan generation, dispatch, packing and scatter on a Linux CPU.

| Same first 11 requests | MAIN42 E | MAIN43 C |
|---|---:|---:|
| Computed prefill tokens/s | 6.672 | 10.829 |
| Decode tokens/s | 3.556 | 4.200 |
| TPOT (ms) | 281.21 | 238.12 |
| TTFT median (ms) | 4647 | 2778 |
| Content gap p50/p95 (ms) | 266/417 | 220/296 |
| Total elapsed requests (s) | 191.02 | 130.92 |
| Startup through API ready (s) | 120.00 | 46.04 |
| Peak sampled HBM PD0/PD1 (MiB) | 7564.75/7324.75 | 2632.75/4844.75 |

Both runs used 893 computed prompt tokens, 203 decode intervals and the same 214 sampled IDs. These are separate runs with different storage and warm-cache conditions. Startup excludes the one-time local model copy. Seven diagnostic requests on the local core compared slim with full. All 5,413 routed input, ID, coefficient and output hash records matched, as did 132 sampled IDs. The median Top8 call fell from 4.429 to 1.980 ms. The diagnostic runs include hash overhead.

MAIN43 C also completed four English and Chinese 128/256-token generations at 4.621 decode tokens/s combined. Across all 15 requests the rate was 4.526, or 3.023 sampled tokens/s counting full request time. Across the run 36,343 Top8 calls submitted 1,308,348 commands and waited 145,372 times. All 16 queues closed. Peak sampled engine RSS reached 6.73 GiB and swap 215 MiB. Major faults persisted. This does not establish sustained 5 tokens/s or long-context quality. The four strict 128/512 retrieval tests failed their output format contract, with both expected words in order on three of four. See the [quality notes](quality.md).
