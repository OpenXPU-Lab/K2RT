# D128 split-KV attention on KL1

This experiment compares a serial per-head baseline and a partitioned version using the same D128 arithmetic, page layout, captured inputs and resident timing boundary. The baseline walks all visible pages in one CL worker per query-head. The split route assigns page ranges to separate workers and merges their FP32 states in a second CL launch. Both routes use four clusters, sixteen cores per cluster, fenced transfers and one terminal wait.

The shared calculation uses four FP32 dot lanes, a scale of `1/sqrt(128)`, an eight-degree range-reduced exponential and FP32 normalization. Each split uses only the input's visible causal prefix. The stable merge rescales each weighted value and normalizer to the maximum of the participating splits. The partitions change FP32 accumulation order. Every full result passes a direct binary64 attention calculation rounded once to FP32, with absolute error ≤ `3e-5` and per-head relative L2 ≤ `0.001`. The machine replay checks result bytes, scratch state, memory spans, fences and division of logical pages. Guards and all read-only buffers are independently checked after device execution.

## Geometry and data

The five base pointers are Q, K, V, metadata and Y and the six scalars are query count, query-head count, KV-head count, context, pool size and paged flag. Each Q/Y row has four physical 128-channel head slots. Each K/V buffer is `[kv_heads, pool_pages, 16, 128]` FP32. Metadata has a 32-word table of prefix lengths followed by one physical page ID per logical page, padded to 64 bytes. An active head can share one KV head, use its own KV head, or share two KV heads between four query heads. Inactive heads and zero visible prefixes write positive zero. A visible out-of-range page, prefix, nonfinite component or magnitude above 16 writes canonical quiet NaN to the affected head.

The split replaces Y with scratch and adds `shift`, in `[0,3]`, to select `2**shift` ranges. The merge takes scratch and Y, followed by query count, head count and shift. Scratch uses one 576-byte record per physical query-head-split. A record contains 128 FP32 weighted sums, the FP32 maximum and denominator, a U32 status (empty 0, live 1, invalid 2) and 52 zero bytes. Maximum merge LM state footprint is 4,608 bytes before stack or output. The planner needs disjoint 64-byte-aligned views inside individual 4 GiB apertures, all on the same owner. `wide.xpu` enforces up to 32 queries, 4,096 logical tokens and 512 pool pages. Qualification is limited to the cases in the supplied proof.

The four true inputs are byte-pinned MiniCPM5 Q/K/V from the established wide GGML attention capture of `warehouse1864`. The extractor checks shapes, original strides and the recorded causal mask. It uses the exact Q FP32 values and widens original K/V binary16 values to FP32. It selects one query row and one or four original D128 query heads that share one of the model's KV heads. It preserves logical token order and scatters pages in the physical pool. Unused slots contain poison. This replays constituent GQA computations, with a direct FP64 reference for the captured operands. Timing excludes the host conversion and page packing.

| Workload | Source site | Active query heads | Visible keys |
| --- | --- | ---: | ---: |
| `one` | L0, q32 at 1792, row 31 | 1 | 1,824 |
| `four` | L21, q32 at 1792, row 30 | 4 | 1,823 |
| `hold-one` | L21, q8 at 1856, row 6 | 1 | 1,863 |
| `hold-four` | L0, q8 at 1856, row 7 | 4 | 1,864 |

## Reproduce

Run `build.sh` in the disconnected KL1 build container with K2RT at `/src`, the pinned SDK at `/pkg/sdk.tgz` and a separate fresh `/out`. Each stage has two independently linked copies. Run the proof on the host. Diagnostic cases require no capture directory. The true cases require each named source site's `Q`, `K`, `V` and `mask` `.bin` and `.layout` files. The historical source bytes can stay in the original capture directory.

```sh
bash /src/tensor/kl1_hpc_split128/build.sh
python3 -B -m tensor.kl1_hpc_split128.proof "$build" --case diag \
  --case poison --case bad-page --case bad-length --shift 2 --out "$diagnostic_proof"
python3 -B -m tensor.kl1_hpc_split128.proof "$build" --case four \
  --case hold-four --shift 2 --captures "$capture_tensors" --out "$performance_proof"
```

The controller provides the device owner grants and qualified provider. Start with a diagnostic window. For a proof-qualified performance workload, use the same capture directory and shift. The runner alternates warm AB and BA pairs, stores every output and verifies both final bytes against their respective machine replay. It repopulates the output sentinels and scratch sentinel outside every timed interval. Each pair uses three physical CL tasks, including the two candidate launches. Timing includes prepared submission and one terminal wait per arm.

```sh
python3 -B -m tensor.kl1_hpc_split128.run --native "$provider" \
  --native-sha256 "$provider_sha256" --grants "$grants" --build "$build" \
  --proof "$performance_proof" --proof-sha256 "$proof_sha256" --pd 0 \
  --case four --shift 2 --warm-pairs 4 --captures "$capture_tensors" --out "$new_directory"
```
